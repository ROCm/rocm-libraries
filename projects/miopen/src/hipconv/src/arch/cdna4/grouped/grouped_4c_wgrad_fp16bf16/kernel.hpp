#include "config.hpp"
#include "config_table.hpp"
#include "config_desc.hpp"

// Implements the weights-gradient (wgrad) kernel for grouped convolution with 4 channels per group.
//
// This kernel uses the streaming overlap-add approach used by all the grouped convolution
// kernels in this folder. Specifically, it is based on the 16 channels per group
// wgrad kernel in grouped_16c_wgrad_fp16bf16.h
//
// One detail specific to this kernel is that each workgroup processes 16 channel-groups
// in parallel using __builtin_amdgcn_mfma_f32_4x4x4f16, which issues instruction
// V_MFMA_F32__4x4x4_16B_F16 for processing a batch of 16 M(4) x N(4) x K(4) matrix
// multiplies in parallel. This instruction has just 1/4th the arithmetic throughput
// of the M(16) x N(16) x K(32) mfma instruction, but this kernel is memory bound,
// so we prefer the slower instruction because it matches the 4 channels per
// group perfectly.
//
// Similar to the kernel in grouped_16c_wgrad_fp16bf16.h, this reduces along the
// width of the feature map, albeit Config.waves_q * Config.wave_q4 * 4 columns
// per work-group. Workgroups that process the same groups of channels reduce their partial
// gradients through the global memory weights-gradient output tensor using atomicAdd.
//
// Each workgroup processes a tile equal to the full height of the input and output-gradient (delta)
// feature map. To produce the final result, the kernel uses atomic adds to combine the weights
// gradients from each workgroup. The workgroup schedule distributes channel groups across
// XCDs so that each channel group is local to the L2 cache on a single XCD. This makes the
// atomicAdd reduction fast.
//
// Because the 4x4x4 MFMA only reduces 4 columns per instruction, multiple waves (waves_q)
// tile along the q-dimension to cover enough output columns. These waves produce partial sums
// for the same weight gradients and must be reduced in LDS before the final atomicAdd.

#include "kv_descriptor.h"
#include "direction_field.h"
#include "bunnies_cdna4.hpp"
#include "grouped_conv_kernel.h"
#include "matrix_layout.h"
#include "swizzle.h"
#include "detail.h"
#include "types.h"
#include "../mfma_dispatch.h"
#include "../depth_taps.h"
#include "../../input_type_dispatch.h"
#include "../launch_cost.h"
#include "../wgrad_4c_store.h"
#include "../../narrow_dw.h"
#include "mathutil.h"
#include "launch_params.h"
#include "transpose_lds_layout.h"
#include "hip_util.h"
#include "memory.h"
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace hipconv::cdna4::grouped_4c_wgrad
{

using namespace hipconv;
using namespace hipconv::cdna4;

template <Config cfg, DataType DT>
__device__ void conv2d_grouped_4c_wgrad_fp16_cdna4_nhwc_impl(const ToType<DT>* __restrict__ input,
                                                             const ToType<DT>* __restrict__ delta,
                                                             float* __restrict__ wgrad,
                                                             int N,
                                                             int groups,
                                                             int c_per_group,
                                                             int k_per_group,
                                                             int hi,
                                                             int wi,
                                                             int ho,
                                                             int wo,
                                                             int fy,
                                                             int fx,
                                                             int sy,
                                                             int sx,
                                                             int dy,
                                                             int dx,
                                                             int py,
                                                             int px,
                                                             DepthParams dp)
{
    using datatype_t      = ToType<DT>;
    using datatypex4_t    = std::conditional_t<DT == DataType::bf16, bf16x4_t, fp16x4_t>;
    using ResultLayout    = MatrixLayout<4, 4, 16, float>;
    using TransposeLayout = TransposeLDSLayout<4, 4, 16>;
    using int16x4_t       = __attribute__((ext_vector_type(4))) short;
    using Sw              = SwizzleT<cfg.block_c()>;

    constexpr int BLOCK_C  = cfg.block_c();
    constexpr int BLOCK_C8 = BLOCK_C / 8;

    constexpr int WAVE_Q_COLS   = cfg.wave_q4 * 4;
    constexpr int BLOCK_Q_TOTAL = cfg.waves_q * WAVE_Q_COLS;
    constexpr int BLOCK_W_TOTAL = BLOCK_Q_TOTAL + (cfg.kw - 1);

    constexpr int NUM_INPUT_LDS_BUFFERS    = 2;
    constexpr int NUM_DELTA_LDS_BUFFERS    = 2;
    constexpr int INPUT_LDS_BUFFER_SIZE_C8 = BLOCK_C8 * BLOCK_W_TOTAL;
    constexpr int DELTA_LDS_BUFFER_SIZE_C8 = BLOCK_C8 * BLOCK_Q_TOTAL;

    constexpr int COMPUTE_LDS_SIZE = NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_SIZE_C8 +
                                     NUM_DELTA_LDS_BUFFERS * DELTA_LDS_BUFFER_SIZE_C8;
    constexpr int COMPUTE_LDS_BYTES = (int)sizeof(uint4) * COMPUTE_LDS_SIZE;

    constexpr int NATURAL_K_STRIDE  = cfg.kh * cfg.kw * GROUP_SIZE;
    constexpr int STAGING_K_STRIDE  = NATURAL_K_STRIDE + 1;
    constexpr int NUM_K             = cfg.block_groups() * GROUP_SIZE;
    constexpr int STAGING_SLOT_SIZE = NUM_K * STAGING_K_STRIDE;
    constexpr int STAGING_LDS_BYTES = cfg.waves_q * STAGING_SLOT_SIZE * (int)sizeof(float);
    constexpr int TOTAL_LDS_BYTES =
        COMPUTE_LDS_BYTES > STAGING_LDS_BYTES ? COMPUTE_LDS_BYTES : STAGING_LDS_BYTES;

    __shared__ char lds_raw[TOTAL_LDS_BYTES];
    uint4* input_lds = reinterpret_cast<uint4*>(lds_raw);
    uint4* delta_lds = input_lds + NUM_INPUT_LDS_BUFFERS * INPUT_LDS_BUFFER_SIZE_C8;

    const int tid  = threadIdx.x;
    const int wave = tid / WAVE_SIZE;
    const int lane = tid % WAVE_SIZE;

    // Wave mapping: waves_g waves along groups, waves_q waves along q.
    const int wave_g        = wave % cfg.waves_g;
    const int wave_q        = wave / cfg.waves_g;
    const int wave_q_offset = wave_q * WAVE_Q_COLS;

    const int block_group_idx = blockIdx.x;
    const int block_q         = static_cast<int>(blockIdx.y) * BLOCK_Q_TOTAL;
    const int block_group     = block_group_idx * cfg.block_groups();
    const int block_c8        = block_group * GROUP_SIZE / 8;

    const int C  = groups * GROUP_SIZE;
    const int C8 = C / 8;

    // Accumulators: one per (r, s) filter position.
    constexpr auto Zero = fp32x4_t{0.f, 0.f, 0.f, 0.f};
    fp32x4_t acc[cfg.kh * cfg.kw];
    for(int i = 0; i < cfg.kh * cfg.kw; i++)
        acc[i] = Zero;

    // Delta register circular buffer: kh rows × wave_q4 Q-tiles.
    datatypex4_t delta_regs[cfg.kh][cfg.wave_q4];

    auto input_bytes = static_cast<size_t>(hi) * wi * C * sizeof(datatype_t);

    // Stride 2 runs as stride 1 over delta upsampled by UPS; off-sample rows/columns load as zeros.
    constexpr int UPS = cfg.stride;

    auto delta_bytes = static_cast<size_t>(ho) * wo * C * sizeof(datatype_t);

    // Multi-pass loading setup.
    constexpr int INPUT_LOAD_PASSES = divup(BLOCK_W_TOTAL * BLOCK_C8, cfg.threads());
    constexpr int DELTA_LOAD_PASSES = divup(BLOCK_Q_TOTAL * BLOCK_C8, cfg.threads());

    // TransposeLDSLayout<4,4,16>:
    //   row(lane, 0) = (lane/4)%4  — q-column within 4-col tile
    //   col(lane) = 0              — always 0 (M=4, reads 4 consecutive elements)
    //   batch(lane) = ((lane/16)*4 + lane%4) % 16  — group index (0..15)
    const int lane_row0  = TransposeLayout::row(lane, 0);
    const int lane_batch = TransposeLayout::batch(lane);

    // Pre-compute swizzled c4 index for transpose reads (lane-constant).
    // Each lane reads from its batch's group within the wave_g tile.
    const int lane_c4 = wave_g * GROUPS_PER_WAVE + lane_batch;

    // Load one tile of delta from LDS to registers (single ds_read per tile).
    auto load_delta_q4_lds = [&](int buf, int q4) -> datatypex4_t {
        auto* base = reinterpret_cast<int16x4_t*>(delta_lds + buf * DELTA_LDS_BUFFER_SIZE_C8);
        int off    = Sw::offset_uint2(wave_q_offset + q4 * 4 + lane_row0, lane_c4);
        return __builtin_bit_cast(datatypex4_t,
                                  __builtin_amdgcn_ds_read_tr16_b64_v4i16(&base[off]));
    };

    // Load one delta row from LDS to registers.
    auto load_delta_lds = [&](int buf, int slot) {
        static_for<cfg.wave_q4>(
            [&]<int Q4>() { delta_regs[slot][Q4] = load_delta_q4_lds(buf, Q4); });
    };

    // Load one input column-tile from LDS to registers.
    auto load_input_lds = [&](int buf, int col) -> datatypex4_t {
        auto* base = reinterpret_cast<int16x4_t*>(input_lds + buf * INPUT_LDS_BUFFER_SIZE_C8);
        int off    = Sw::offset_uint2(wave_q_offset + col + lane_row0, lane_c4);
        return __builtin_bit_cast(datatypex4_t,
                                  __builtin_amdgcn_ds_read_tr16_b64_v4i16(&base[off]));
    };

    const WgradDepthBlock depth_block = wgrad_depth_block(blockIdx.z, dp);
    if(!depth_block.live)
        return;
    const int block_tap   = depth_block.tap;
    const int block_plane = depth_block.delta_plane;
    const int block_n     = depth_block.input_plane;
    using arch            = bunnies::arch_cdna4;
    // Each buffer descriptor spans the workgroup's plane of X or dY; grouped_wgrad_planes_fit
    // bounds the span.
    const auto input_rsrc =
        arch::make_buffer(input + (size_t)block_n * hi * wi * C, input_bytes / sizeof(datatype_t));
    const auto delta_rsrc = arch::make_buffer(delta + (size_t)block_plane * ho * wo * C,
                                              delta_bytes / sizeof(datatype_t));
    {
        // Precompute per-pass load info (invariant across rows).
        uint32_t input_global_offsets[INPUT_LOAD_PASSES];
        bool input_active[INPUT_LOAD_PASSES];
        uint4* input_store_lds_addrs[INPUT_LOAD_PASSES];
        for(int pass = 0; pass < INPUT_LOAD_PASSES; pass++)
        {
            int lds_idx                 = tid + pass * cfg.threads();
            input_active[pass]          = (lds_idx < BLOCK_W_TOTAL * BLOCK_C8);
            input_store_lds_addrs[pass] = &input_lds[lds_idx];
            if(input_active[pass])
            {
                int col        = Sw::x(lds_idx);
                int c8_idx     = Sw::c8(lds_idx);
                int global_col = (block_q - px) + col;
                if(global_col >= 0 && global_col < wi)
                    input_global_offsets[pass] =
                        sizeof(uint4) * ((size_t)global_col * C8 + block_c8 + c8_idx);
                else
                    input_global_offsets[pass] = input_bytes;
            }
        }

        uint32_t delta_global_offsets[DELTA_LOAD_PASSES];
        bool delta_active[DELTA_LOAD_PASSES];
        uint4* delta_store_lds_addrs[DELTA_LOAD_PASSES];
        for(int pass = 0; pass < DELTA_LOAD_PASSES; pass++)
        {
            int lds_idx                 = tid + pass * cfg.threads();
            delta_active[pass]          = (lds_idx < BLOCK_Q_TOTAL * BLOCK_C8);
            delta_store_lds_addrs[pass] = &delta_lds[lds_idx];
            if(delta_active[pass])
            {
                int col      = Sw::x(lds_idx);
                int c8_idx   = Sw::c8(lds_idx);
                int global_q = block_q + col;
                if(global_q >= 0 && global_q % UPS == 0 && global_q / UPS < wo)
                    delta_global_offsets[pass] =
                        sizeof(uint4) * ((size_t)(global_q / UPS) * C8 + block_c8 + c8_idx);
                else
                    delta_global_offsets[pass] = delta_bytes;
            }
        }

        const size_t input_row_stride = (size_t)wi * C8 * sizeof(uint4);
        const size_t delta_row_stride = (size_t)wo * C8 * sizeof(uint4);

        // Load one input row asynchronously from global memory to LDS.
        auto load_input_global = [&](int buf, int y) {
            for(int pass = 0; pass < INPUT_LOAD_PASSES; pass++)
            {
                if(input_active[pass])
                {
                    uint32_t global_offset = (y >= 0 && y < hi)
                                                 ? input_global_offsets[pass] + y * input_row_stride
                                                 : static_cast<uint32_t>(input_bytes);
                    __builtin_amdgcn_raw_ptr_buffer_load_lds(input_rsrc,
                                                             input_store_lds_addrs[pass] +
                                                                 buf * INPUT_LDS_BUFFER_SIZE_C8,
                                                             16,
                                                             global_offset,
                                                             0,
                                                             0,
                                                             0);
                }
            }
        };

        // Load one delta row asynchronously from global memory to LDS.
        auto load_delta_global = [&](int buf, int p) {
            for(int pass = 0; pass < DELTA_LOAD_PASSES; pass++)
            {
                if(delta_active[pass])
                {
                    uint32_t global_offset =
                        (p >= 0 && p % UPS == 0 && p / UPS < ho)
                            ? delta_global_offsets[pass] + (p / UPS) * delta_row_stride
                            : static_cast<uint32_t>(delta_bytes);
                    __builtin_amdgcn_raw_ptr_buffer_load_lds(delta_rsrc,
                                                             delta_store_lds_addrs[pass] +
                                                                 buf * DELTA_LDS_BUFFER_SIZE_C8,
                                                             16,
                                                             global_offset,
                                                             0,
                                                             0,
                                                             0);
                }
            }
        };

        // Prologue: pre-fill delta circular buffer with rows before main loop.
        for(int r = 0; r < cfg.kh - 1; r++)
        {
            int p = py - (cfg.kh - 1) + r;
            load_delta_global(0, p);
            wait_vmcnt<0>();
            __syncthreads();
            load_delta_lds(0, r);
            __syncthreads();
        }

        // Issue first input row load and first main-loop delta load (both async).
        load_input_global(0, 0);
        load_delta_global(0, py);

        int tic = 1;
        int toc = 0;

        // Process a full kh-block of rows.
        auto process_kh_block = [&](int y_base) {
            static_for<cfg.kh>([&]<int Y_LOCAL>() {
                int y = y_base + Y_LOCAL;

                wait_vmcnt<0>();
                __syncthreads();

                if((y + 1) < hi)
                {
                    load_input_global(tic, y + 1);
                    load_delta_global(tic, y + 1 + py);
                }

                constexpr int DELTA_SLOT = (cfg.kh - 1 + Y_LOCAL) % cfg.kh;
                load_delta_lds(toc, DELTA_SLOT);

                static_for<cfg.kw>([&]<int S>() {
                    static_for<cfg.wave_q4>([&]<int Q4>() {
                        datatypex4_t input_reg = load_input_lds(toc, Q4 * 4 + S);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int SLOT  = (cfg.kh - 1 + Y_LOCAL - R + cfg.kh) % cfg.kh;
                            acc[R * cfg.kw + S] = mfma_4x4x4_16b(
                                input_reg, delta_regs[SLOT][Q4], acc[R * cfg.kw + S]);
                        });
                    });
                });

                tic ^= 1;
                toc ^= 1;
            });
        };

        int y_base = 0;
        for(; y_base + cfg.kh <= hi; y_base += cfg.kh)
            process_kh_block(y_base);

        // Remainder: leftover rows that don't fill a full kh-block.
        {
            int num_remainder = hi - y_base;
            static_for<cfg.kh>([&]<int Y_LOCAL>() {
                if(Y_LOCAL >= num_remainder)
                    return;
                int y = y_base + Y_LOCAL;

                wait_vmcnt<0>();
                __syncthreads();

                if((y + 1) < hi)
                {
                    load_input_global(tic, y + 1);
                    load_delta_global(tic, y + 1 + py);
                }

                constexpr int DELTA_SLOT = (cfg.kh - 1 + Y_LOCAL) % cfg.kh;
                load_delta_lds(toc, DELTA_SLOT);

                static_for<cfg.kw>([&]<int S>() {
                    static_for<cfg.wave_q4>([&]<int Q4>() {
                        datatypex4_t input_reg = load_input_lds(toc, Q4 * 4 + S);
                        static_for<cfg.kh>([&]<int R>() {
                            constexpr int SLOT  = (cfg.kh - 1 + Y_LOCAL - R + cfg.kh) % cfg.kh;
                            acc[R * cfg.kw + S] = mfma_4x4x4_16b(
                                input_reg, delta_regs[SLOT][Q4], acc[R * cfg.kw + S]);
                        });
                    });
                });

                tic ^= 1;
                toc ^= 1;
            });
        }
    }

    // Epilogue: LDS-staged coalesced atomicAdd with wave-q reduction.
    //
    // Phase 1: Each wave writes its accumulators to its own staging slot in LDS.
    // Phase 2: Reduce across waves_q to produce a single set of weight gradients.
    // Phase 3: Coalesced atomicAdd from LDS slot 0 to global memory.
    float* staging_lds = reinterpret_cast<float*>(lds_raw);

    // ResultLayout<4,4,16,float>:
    //   outer(lane) = lane % 4        → k within group
    //   inner(lane, idx) = idx        → c within group
    //   batch(lane) = (lane/4) % 16   → group index
    const int lane_k    = ResultLayout::outer(lane);
    const int lane_grp  = ResultLayout::batch(lane);
    const int k_in_tile = (wave_g * GROUPS_PER_WAVE + lane_grp) * GROUP_SIZE + lane_k;

    wait_vmcnt<0>();
    __syncthreads();

    for(int r = 0; r < cfg.kh; r++)
        for(int s = 0; s < cfg.kw; s++)
            for(int idx = 0; idx < 4; idx++)
            {
                int c_local    = ResultLayout::inner(lane, idx);
                int lds_offset = wave_q * STAGING_SLOT_SIZE + k_in_tile * STAGING_K_STRIDE +
                                 r * cfg.kw * GROUP_SIZE + s * GROUP_SIZE + c_local;
                staging_lds[lds_offset] = acc[r * cfg.kw + s][idx];
            }
    __syncthreads();

    // Phase 2: Reduce across waves_q (iterate over padded layout).
    for(int i = tid; i < STAGING_SLOT_SIZE; i += cfg.threads())
    {
        float sum = 0.f;
        for(int wq = 0; wq < cfg.waves_q; wq++)
            sum += staging_lds[wq * STAGING_SLOT_SIZE + i];
        // Each i-value is owned by one thread for reading and writing,
        // so there is no race condition here.
        staging_lds[i] = sum;
    }
    __syncthreads();

    // Phase 3: Coalesced atomicAdd from slot 0 to global memory.
    // Remap from padded staging layout to natural KRSC layout.
    add_wgrad_tile_4c<NUM_K, cfg.kh, cfg.kw, STAGING_K_STRIDE, cfg.threads()>(
        wgrad, staging_lds, block_group * GROUP_SIZE, c_per_group, block_tap, dp.kd, tid);
}

template <Config cfg, DataType DT>
__global__ void conv2d_grouped_4c_wgrad_fp16_nhwc_cdna4(const ToType<DT>* __restrict__ input,
                                                        const ToType<DT>* __restrict__ delta,
                                                        float* __restrict__ wgrad,
                                                        int N,
                                                        int groups,
                                                        int c_per_group,
                                                        int k_per_group,
                                                        int hi,
                                                        int wi,
                                                        int ho,
                                                        int wo,
                                                        int fy,
                                                        int fx,
                                                        int sy,
                                                        int sx,
                                                        int dy,
                                                        int dx,
                                                        int py,
                                                        int px,
                                                        DepthParams dp)
{
    conv2d_grouped_4c_wgrad_fp16_cdna4_nhwc_impl<cfg, DT>(input,
                                                          delta,
                                                          wgrad,
                                                          N,
                                                          groups,
                                                          c_per_group,
                                                          k_per_group,
                                                          hi,
                                                          wi,
                                                          ho,
                                                          wo,
                                                          fy,
                                                          fx,
                                                          sy,
                                                          sx,
                                                          dy,
                                                          dx,
                                                          py,
                                                          px,
                                                          dp);
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device&,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    auto typed_launch = [&]<DataType DT>() {
        using dtype = ToType<DT>;
        run_fp32_sum_wgrad(par, out, workspace, stream, [&](float* sum) {
            conv2d_grouped_4c_wgrad_fp16_nhwc_cdna4<cfg, DT>
                <<<lp.grid, lp.block_size, 0, stream>>>(static_cast<const dtype*>(in),
                                                        static_cast<const dtype*>(wei),
                                                        sum,
                                                        par.n,
                                                        groups_of_4(par),
                                                        par.channels_per_group(),
                                                        par.filters_per_group(),
                                                        par.h,
                                                        par.w,
                                                        par.p,
                                                        par.q,
                                                        par.kh,
                                                        par.kw,
                                                        par.stride_h,
                                                        par.stride_w,
                                                        par.dilation_h,
                                                        par.dilation_w,
                                                        par.pad_h,
                                                        par.pad_w,
                                                        DepthParams::of(par));
        });
    };
    dispatch_half_type(par.input_type, typed_launch);
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        handles.main = kernel_handle(conv2d_grouped_4c_wgrad_fp16_nhwc_cdna4<cfg, DT>);
    });
    return handles;
}

class Grouped_4C_F16_WgradConvKernel : public GroupedWgradConvKernel
{
public:
    constexpr Grouped_4C_F16_WgradConvKernel(const Config& cfg, LaunchFn launch_fn)
        : GroupedWgradConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    // fp16/bf16-only TU (tf32 wgrad is a separate *_wgrad_tf32 TU). The base
    // is_applicable now also accepts tf32, so reject non-fp16/bf16 here to avoid
    // mis-collecting this kernel for a tf32 request (which would reinterpret the
    // fp32 buffers as fp16/bf16).
    bool is_applicable(const Device& dev, const ConvParams& par) const override
    {
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        return GroupedWgradConvKernel::is_applicable(dev, par);
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        if(par.direction != cfg_.direction)
            return false;
        if((groups_of_4(par) % cfg_.block_groups()) != 0)
            return false;
        // Reject wider Q tiling when the selected block width would be at least twice par.q.
        if(cfg_.wave_q4 > 1 && cfg_.block_q() >= 2 * virtual_q(par))
            return false;
        if(par.stride_h != cfg_.stride || par.stride_w != cfg_.stride)
            return false;
        if(!grid_fits(get_launch_params(dev, par)))
            return false;
        return true;
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams& par) const override
    {
        auto blocks_q = divup(virtual_q(par), cfg_.block_q());
        auto blocks_c = divup(groups_of_4(par), cfg_.block_groups());

        LaunchParams launch;
        launch.grid       = dim3(blocks_c, blocks_q, grid_extent(int64_t(par.n) * par.e * par.kd));
        launch.block_size = dim3(cfg_.threads(), 1, 1);
        return launch;
    }
    // Each wave issues kw * wave_q4 * kh MFMA 4×4×4 (batch 16) per input row.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return grouped_wgrad_launch_cost(par,
                                         get_launch_params(dev, par),
                                         cfg_,
                                         {.mfma       = MFMA_4X4X4_BATCH16,
                                          .waves      = cfg_.waves(),
                                          .row_mfmas  = mfmas_per_row(),
                                          .group_size = par.channels_per_group()},
                                         resources_of(launched_kernels(dev, par).main),
                                         dev.cu_count);
    }
    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }
    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& par) const override
    {
        return narrow_dw_workspace(par);
    }

protected:
    int group_channels() const override { return 4; }
    bool supports_two_channels() const override { return true; }
    int mfmas_per_row() const override { return cfg_.wave_q4; }
    int wave_partials() const override { return cfg_.waves_q; }
    int instruction_k() const override { return 4; }
    bool supports_stride2() const override { return true; }
    bool supports_narrow_dw() const override { return true; }

private:
    // Width of the upsampled delta grid the kernel walks.
    int virtual_q(const ConvParams& par) const { return (par.q - 1) * cfg_.stride + 1; }

    const Config& cfg_;
};


} // namespace hipconv::cdna4::grouped_4c_wgrad
