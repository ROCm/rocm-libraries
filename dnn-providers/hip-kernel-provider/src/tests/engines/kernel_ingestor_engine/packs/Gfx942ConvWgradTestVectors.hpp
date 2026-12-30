// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// clang-format off
// GENERATED test data, do not edit: projects/hipdnn/tools/IngestorGenerator/tools/
// make_gfx942_conv_wgrad_aot_test_vectors.py. The shipped catalog's KMD metadata, and the
// launch plans of the rocKE adapter rocke/library/builders/common/
// convolution_backward_filter_gfx942.py (gfx942_conv_wgrad_aot_plan) on synthetic problems.

#include <array>
#include <cstdint>
#include <vector>

namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_test_vectors
{

/// n, c, k, hi, wi, y, x, strideH, strideW, padH, padW, dilationH, dilationW, groups,
/// dwFloat (the graph's dW is fp32).
using ProblemValues = std::array<int64_t, 15>;

/// One catalog instance: its dtype and its KMD fields as name=value;..., those at
/// their KMD default_value (DEFAULT_FIELDS) left out.
struct CatalogInstance
{
    const char* dtype;
    const char* fields;
};

/// The KMD fields that hold strings; every other one is an int.
inline constexpr std::array<const char*, 7> STRING_FIELDS{"dtype", "pipeline", "epilogue", "instance_id", "layout", "direct_variant", "lds_layout"};

/// The KMD fields with a default_value, as name=value;...
inline constexpr const char* DEFAULT_FIELDS = "kernel_family=0;direct_variant=none;filter_h=0;filter_w=0;stride_h=0;stride_w=0;pad_h=0;pad_w=0;dilation_h=0;dilation_w=0;cpg=0;kpg=0;ho_per_block=0;mfma_k=0;waves_c=0;waves_k=0;waves_q=0;pingpong=0;prefetch=0;q_groups=0;row_unroll=0;rows_per_seg=0;target_blocks=0;unfold_n=0;wave_c16=0;wave_k16=0;lanes_c=0;lanes_w=0;channels=0;strip=0;threads=0;q_tiles=0;rows_per_chunk=0;wave_q4=0;taps=0";

inline const std::vector<CatalogInstance>& catalogInstances()
{
    static const std::vector<CatalogInstance> s_instances{
        {"bf16", "dtype=bf16;tile_m=64;tile_n=32;tile_k=64;warp_m=2;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=04172e9ac76727640d406776f7bcc919ece68638;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=32;warp_m=2;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=084f5b445e543320c40b90cedc568a0a7ddf59d7;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=4;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=14ea89dd1e7c8a2e91c5c7dc98f93c7f1bb0a764;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=64;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=1;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=1ac5cfeeacbc8bb6b5f8fce246d798a02d6dabc7;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=64;tile_k=32;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=1b40536d998adf2ddc00a8cdb406eee907a350f7;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=192;tile_k=64;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=23c07e65d4fecd646d4790c7cfd62424e1672b0c;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=25b44eee870aa296845944a2eb777bb1b94e1efa;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=256;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=26139ca0fce91a1517707e9cd636faa3bb1c9ba4;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=192;tile_n=192;tile_k=16;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=27f0bd7f2170d35b5236df15e173ba81fed6535d;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=0;async_dma=0;unroll_k=0;lds_k_pad=0;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=28b031896caeb6def3154334d369f705d50d4565;layout=NHWC;kernel_family=2;direct_variant=direct_wgrad_ws_reduce"},
        {"bf16", "dtype=bf16;tile_m=256;tile_n=128;tile_k=16;warp_m=8;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=29dbf25912cc699f9aebcb3d20bd5d30178fac3d;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=256;tile_n=256;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=30d3adc490162703370c6de375cd871c36113554;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=256;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=34b09200f02af89cdd7544657008bd76e8efc18e;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=32;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=3bfe1551d9b0630c51b1de4e7b228d2170f8c2c6;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=256;tile_k=32;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=409b610092d2e97649cc2178495ad7d89903215c;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=4992d5a55cf63d0fc2f477cef7ed421fce8ca6a5;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=64;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=4d66dab316d190510cf1d23d0057f9471ee3622b;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=32;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=54eb2f818ce7a3c950cb7ad948a97079d9483b92;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=144;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=597a1504697b2680a6b9e37c9ea8d3645d78b156;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=192;tile_k=16;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=60658eca5a1bb4de72e1b89560f379e22c469709;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=0;async_dma=0;unroll_k=0;lds_k_pad=0;lds_layout=default;group_merge=1;ws_replicas=1;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=6152dbc9fae84c0eedfc408d81ca7113e58b0342;layout=NHWC;kernel_family=2;direct_variant=direct_wgrad_ws_reduce"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=256;tile_k=16;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=636edca4c6976d2ba2a43916eb23d2f72dff2fa5;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=128;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=6c7278d8f040cb70271df0358d2572a5982215e3;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=32;tile_k=64;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=4;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=7caf5b394a265e2577d348a6babcf762b8f6fd07;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=32;tile_n=32;tile_k=64;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=811554fed297aebcb072542ca9f48ab73a6c2910;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=32;tile_n=32;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=829736f236880fe20c133c28196c5678049ae89d;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=32;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=89a2bead4971dcd9f31a5e65d877aafb4f6e7388;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=192;tile_k=16;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=937e611a3c5b9abef6dd880ae2cbab6f09ab261a;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=0;async_dma=0;unroll_k=0;lds_k_pad=0;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=9692dc5298512d1db9e937dce7663b5ee7f456a7;layout=NHWC;kernel_family=1;direct_variant=direct_wgrad_dw_cols;filter_h=11;filter_w=11;stride_h=1;stride_w=1;pad_h=5;pad_w=5;dilation_h=1;dilation_w=1;cpg=1;kpg=1;target_blocks=2048;channels=3;strip=16;threads=256"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=64;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=9951105300375dcbd1cc2b73b3bbdbd222f628ef;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=128;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=ae386af62afc9ba284de4c892da4855d0ff302b7;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=128;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=bb112ad70f6463f1b2f93757827fd027a3765131;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=128;tile_k=32;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=cb5ae685e8978bcd0597f71f1ee0abe0bc303d22;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=64;tile_k=32;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=cf14fabeb7378880c7bf5015b8c166e169fff8cf;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=192;tile_n=128;tile_k=16;warp_m=2;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=d7ea07ec6bbf04881d10858ffc289a4c1176ea09;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=192;tile_k=16;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=e3ad9d44616d0f7b675f757c434c871eb502d1f1;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=64;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=4;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=ec58d95e8d499576f9d33df44564253ca2e3c1b7;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=0;async_dma=0;unroll_k=0;lds_k_pad=0;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=f3ecc95bf61c95775821726d8f990d11670bae54;layout=NHWC;kernel_family=2;direct_variant=direct_wgrad_fold;taps=121"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=128;tile_k=64;warp_m=2;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=00167ddc39795c8df5121558bfceea2fe05f5e65;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=128;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=026edb6ce474002f7fb74b41af3142089960d4dd;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=192;tile_k=16;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=042803996340fb38f3b75c4df6db328c89dac6dd;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=128;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=0663108905efc32c0d908c91e28d8cf101527201;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=4;vector_size_b=4;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=06d4c460fee25eddb843cf47cd4796836971edc4;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=64;tile_k=16;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=083b6639bdb71d9e20cc3030829a9b432f7d876d;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=192;tile_k=16;warp_m=2;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=091c02863365619c8d5050594b07769b65c8d2a1;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=256;tile_n=256;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=0d76343cd8e885802edc043c834886cca7afc88c;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=32;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=1280fdd82d16e07c77c8b746875f032afd6a4a41;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=32;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=157a4441f476f5d0b0f9e9317d4472f458c3669a;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=16;warp_m=2;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=16b9ed0c5b3d33334234f4c090fd49f45c11e249;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=192;tile_k=16;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=1f34794800507104bcde5da6835b9e9578520f88;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=128;tile_k=32;warp_m=1;warp_n=8;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=23d1845ba29509f76df157aaaea8cca6471dc3f6;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=32;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=272e49b84c55b684073829ec72dd60f15605d00d;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=256;tile_k=16;warp_m=1;warp_n=8;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=2a98507adf5fd9c1f543e7ab9f45f16739110e4b;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=2e4484f17c71aaf2d449671046b64b6499f1d0ac;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=3ae1b421110c2825ac1bb89bb5fc6e148a049dc9;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=32;tile_k=64;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=3b09118301788a25dcbe0889e5943f8901435ce1;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=3c5ea2a99d372e97e42485b33129c7d79c68ee9a;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=64;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=41cf3444a8c016b8796f0084134dc6c290847a3f;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=4334d7f09db1d1e19e8f05374b6041121f40531f;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=515d6bc84ed746092c61c3aa739406b60226a62e;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=5359d439fbd09f17ab7c888ed9f99649fce8b58f;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=128;tile_k=32;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=59f533729353a51f0de767cbb276f69e61d45f47;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=32;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=5d7d550426dea1cfafa9a300adf98b41aef2ced3;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=32;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=6017b0d5b8f8f2f4d152c91d09230896fcdb5af5;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=0;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=601c19a6f2fe198c714ca5292151774c2bdf8499;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=128;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=719a8bbfe26c13aa62798cab3ede1ea74d23b809;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=1;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=725bca010e08d645ca1444317ab56eb890345162;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=144;tile_k=32;warp_m=2;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=7531df47679c9fa37d40dbf97dedb949934553f0;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=64;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=75aa89a29f240d1cb714da3a504e704907806950;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=64;tile_k=32;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=77064ca55268d9f6398db11db3bcb228bab98a02;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=128;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=8124bb0d8100264fb9bca5ec3a90ae6afd7ad685;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=192;tile_k=16;warp_m=1;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=84f00dc140e308fab10f364f198b6544e1b94b3b;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=86cef79be62166df4e4ef692e62f8fad7a6fa836;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=0;async_dma=0;unroll_k=0;lds_k_pad=0;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=1;two_stage=0;instance_id=88e3913611a6c5d5b68f65f71a2fe7bfe26c529d;layout=NHWC;kernel_family=2;direct_variant=direct_wgrad_ws_reduce"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=32;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=8b1d73d8cd96452d295d6f10adc40cff9e45d926;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=144;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=951ced2cea97c72e923e19c1038b7fccfc45f5f6;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=128;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=4;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=96eb8b197049993738c6eb739f2decf6434498a5;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=32;tile_k=64;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=b3d08e11d3fd4ba3bfe18fe8d4f58ec37771bdd9;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=128;tile_k=16;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=8;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=b73409e8cd690ba1a5fd535df2400d1dbc76307e;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=192;tile_n=192;tile_k=16;warp_m=4;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=b94e8c8e5a32d6844835e4550f9989f326ec84bb;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=192;tile_n=128;tile_k=16;warp_m=2;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=c1fc18a56375c03c95977dcac2c566749fb33a86;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=d5328d2a5b7d94663d2d74cdb305e83e5cd83459;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=128;tile_k=16;warp_m=4;warp_n=4;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=e17fd67f7f59e4ffaadbabab262e9c490f5f8a75;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=16;tile_k=32;warp_m=2;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=e5e42c94afa8b30760c4b5cbe57573c1c498570b;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=256;tile_k=16;warp_m=2;warp_n=8;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=8;vector_size_c=1;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=1;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=f2dd27b939399e55ad291246fd40ada96e5c3aa4;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=144;tile_k=32;warp_m=2;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=16;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;grouped=1;async_dma=0;unroll_k=0;lds_k_pad=4;lds_layout=default;group_merge=16;ws_replicas=8;prefetch_addr=0;prefetch_global_regs=0;split_k=2;two_stage=1;instance_id=f9c1009aaa3a2581e005ba6c3844660552b390a7;layout=NHWC"},
    };
    return s_instances;
}

/// One problem; served has one character per catalogInstances() entry of its dtype,
/// in catalog order ('1' served), and digest folds the plan digest of each served
/// one, in that order, with FNV-1a 64 (each as 8 little-endian bytes).
struct ServedRow
{
    ProblemValues problem;
    const char* dtype;
    const char* served;
    uint64_t digest;
};

inline const std::vector<ServedRow>& servedMatrix()
{
    static const std::vector<ServedRow> s_rows{
        {{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12182266562836972606ULL},
        {{2, 64, 128, 28, 28, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 16615955637815724070ULL},
        {{2, 512, 512, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 128, 0}, "fp16", "000010000000000000000000000000000000000000000000", 3272565713838744959ULL},
        {{4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 64, 0}, "fp16", "001101000100101000100011000001110100011000000001", 2555060288801950386ULL},
        {{4, 3, 3, 64, 64, 11, 11, 1, 1, 5, 5, 1, 1, 3, 0}, "fp16", "000000000000000000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 24, 128, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 15184889689026737525ULL},
        {{4, 16, 16, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 4, 0}, "fp16", "000010000000000000000000000000000000000000000000", 1900272421633181713ULL},
        {{32, 256, 256, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 2996449337181982119ULL},
        {{64, 512, 128, 28, 28, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 2950903669538505207ULL},
        {{8, 256, 256, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 32, 0}, "fp16", "110010111011010111011100111110001010100111111110", 8839975645992771524ULL},
        {{16, 128, 256, 28, 28, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 18160017536761432796ULL},
        {{2, 33, 48, 17, 19, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 8737108921514007559ULL},
        {{16, 256, 256, 112, 112, 3, 3, 1, 1, 1, 1, 1, 1, 256, 0}, "fp16", "001101000100101000100011000001110100011000000001", 3393842073219030724ULL},
        {{8, 128, 128, 28, 28, 5, 5, 1, 1, 2, 2, 1, 1, 128, 0}, "bf16", "00000001000010100000011000000000100000", 18380075100477349539ULL},
        {{4, 256, 256, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 16231795765059265816ULL},
        {{1, 64, 64, 4, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 18417794946656287227ULL},
        {{2, 64, 64, 30, 30, 3, 3, 1, 1, 2, 2, 2, 2, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 9208692808938002304ULL},
        {{1, 64, 64, 4, 4, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12259378036917693216ULL},
        {{32, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 8892204000658128480ULL},
        {{256, 128, 128, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5033723643933887087ULL},
        {{16, 192, 192, 20, 20, 3, 3, 1, 1, 1, 1, 1, 1, 3, 0}, "fp16", "110010111011010111011100111110001010100111111110", 17992963062243333088ULL},
        {{16, 96, 96, 24, 24, 3, 3, 1, 1, 1, 1, 1, 1, 24, 0}, "fp16", "000010000000000000000000000000000000000000000000", 13902653184829703319ULL},
        {{32, 33, 64, 20, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 17817714879763295459ULL},
        {{512, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 6820767773859354925ULL},
        {{2, 64, 64, 32, 32, 3, 3, 1, 1, 2, 1, 2, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 15868610704405566781ULL},
        {{1, 128, 128, 16, 64, 5, 5, 1, 2, 2, 2, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 17491732285035808217ULL},
        {{3, 128, 128, 65, 65, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 7299448566014777247ULL},
        {{1, 8, 320, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 7861013288875598375ULL},
        {{2, 16, 1280, 9, 9, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 13223517912663423674ULL},
        {{1, 4, 320, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "000010100000000000000000000000000000100100000100", 14504629904201307029ULL},
        {{2, 4, 320, 48, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "01101000001000000000000101000000000000", 18398645253109881829ULL},
        {{2, 8, 1280, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 4, 0}, "fp16", "000000100000000000000000000000000000100100000100", 6312423876464337729ULL},
        {{1, 12, 320, 20, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "01101000001000000000000101000000000000", 8870727031861060864ULL},
        {{1, 16, 320, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 6377706821473109304ULL},
        {{1, 20, 320, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "000010100000000000000000000000000000100100000100", 17751951237852495791ULL},
        {{1, 16, 288, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 18268137804947624945ULL},
        {{2, 8, 8, 2, 2, 3, 3, 2, 2, 1, 1, 1, 1, 8, 0}, "fp16", "000101000100101000100011000000110000001000000000", 16034570798644121780ULL},
        {{2, 64, 64, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1}, "fp16", "000000000000000000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 64, 1}, "fp16", "000000000000000000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 3, 3, 64, 64, 11, 11, 1, 1, 5, 5, 1, 1, 3, 1}, "fp16", "000000000000000000000000000000000000000000000000", 14695981039346656037ULL},
        {{64, 256, 64, 256, 256, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "000000000000000000000000000000000000000000000000", 14695981039346656037ULL},
        {{63, 256, 64, 256, 256, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 2572132065051704983ULL},
        {{2, 4096, 4096, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "010000000010010111000000111000000000000000000000", 528784811476607487ULL},
        {{2, 4096, 4096, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "10000100000001000100000010100001000000", 4784623877133221899ULL},
        {{2, 3, 3, 13, 16, 11, 11, 1, 1, 5, 5, 1, 1, 3, 0}, "bf16", "00000000000000000000000000001000000000", 10552984893716287322ULL},
        {{8, 3, 3, 13, 13, 11, 11, 1, 1, 5, 5, 1, 1, 3, 0}, "bf16", "00000000000000000000000000000000000000", 14695981039346656037ULL},
        {{8, 3, 3, 13, 13, 11, 11, 1, 1, 5, 5, 1, 1, 3, 1}, "bf16", "00000000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 192, 48, 28, 31, 5, 5, 1, 1, 0, 0, 1, 1, 3, 0}, "bf16", "11111110101101010101000111110011001010", 13498458932649507546ULL},
        {{8, 96, 16, 4, 4, 3, 3, 2, 2, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 1739815768585971634ULL},
        {{2, 4096, 1024, 7, 10, 5, 5, 1, 1, 0, 0, 1, 1, 16, 0}, "bf16", "11111110101101010101000111110011001010", 6187929691016756834ULL},
        {{2, 512, 1024, 32, 32, 7, 7, 1, 1, 0, 0, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 9169091146102610295ULL},
        {{8, 256, 16, 16, 19, 5, 5, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 1012481801583790566ULL},
        {{16, 64, 640, 8, 11, 5, 5, 1, 1, 0, 0, 1, 1, 2, 0}, "bf16", "11111110101101010101000111110011001010", 1754485959771639825ULL},
        {{16, 192, 320, 13, 13, 7, 7, 1, 1, 0, 0, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 11950155586981251188ULL},
        {{2, 768, 960, 56, 56, 1, 1, 2, 2, 0, 0, 1, 1, 3, 0}, "fp16", "110010111011010111011100111110001010100111111110", 1615814571290861245ULL},
        {{32, 384, 256, 13, 14, 2, 2, 1, 1, 0, 0, 1, 1, 4, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5918083021154861432ULL},
        {{32, 3, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 5461872582175525507ULL},
        {{8, 32, 128, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5135768312452632050ULL},
        {{8, 512, 256, 64, 65, 7, 7, 1, 1, 3, 3, 1, 1, 4, 0}, "fp16", "110010111011010111011100111110001010100111111110", 16645740829521427329ULL},
        {{4, 384, 64, 13, 13, 3, 3, 1, 1, 0, 0, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 4843452863568126568ULL},
        {{8, 16, 8, 56, 112, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 15379520556576642787ULL},
        {{8, 2048, 1024, 13, 26, 1, 1, 2, 2, 0, 0, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 6155650971278428186ULL},
        {{32, 8, 128, 14, 15, 3, 3, 1, 1, 1, 1, 1, 1, 2, 0}, "bf16", "01101000001000000000000101000000000000", 13540412514335902767ULL},
        {{8, 32, 32, 64, 128, 5, 5, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 8441214478627143713ULL},
        {{8, 768, 8192, 13, 13, 3, 3, 4, 4, 0, 0, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 2628178170794357474ULL},
        {{32, 32, 1024, 8, 16, 1, 1, 1, 1, 0, 0, 1, 1, 8, 0}, "fp16", "000010100000000000000000000000000000100100000100", 10749775120798654741ULL},
        {{1, 64, 128, 8, 8, 3, 3, 4, 4, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 15494297170865364914ULL},
        {{32, 16, 8, 7, 8, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 3911292578201351937ULL},
        {{8, 2, 16, 16, 16, 3, 3, 1, 1, 0, 0, 1, 1, 2, 0}, "fp16", "000000100000000000000000000000000000100100000100", 17822209231208401726ULL},
        {{32, 24, 128, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 3961434963712149907ULL},
        {{8, 64, 32, 14, 14, 3, 3, 2, 2, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 16771685081821992555ULL},
        {{8, 256, 8, 7, 14, 7, 7, 1, 1, 3, 3, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 10314740185919173062ULL},
        {{32, 1024, 4096, 64, 65, 2, 2, 1, 1, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 15028328674096150867ULL},
        {{4, 128, 32, 14, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 5484064580134901948ULL},
        {{1, 3072, 2048, 7, 8, 3, 3, 1, 1, 0, 0, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 17182544183338377145ULL},
        {{4, 64, 256, 7, 7, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 2035176838245159041ULL},
        {{4, 4, 64, 16, 16, 7, 7, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "01101000001000000000000101000000000000", 5008798155090322771ULL},
        {{4, 8, 2048, 28, 28, 1, 1, 1, 1, 0, 0, 1, 1, 8, 0}, "bf16", "01001000001000000000000001000000000000", 7152068800368434161ULL},
        {{1, 768, 128, 28, 29, 3, 3, 1, 1, 0, 0, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 4953436488572666998ULL},
        {{8, 192, 256, 64, 65, 3, 3, 1, 1, 1, 1, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 16932611690892807422ULL},
        {{32, 8192, 512, 13, 26, 1, 1, 1, 1, 0, 0, 1, 1, 32, 0}, "fp16", "110010111011010111011100111110001010100111111110", 1496383860008337293ULL},
        {{1, 1, 128, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "bf16", "01001000001000000000000001000000000000", 5734595917261126942ULL},
        {{8, 16, 16, 32, 64, 3, 3, 1, 1, 1, 1, 1, 1, 2, 0}, "bf16", "11111110101101010101000111110011001010", 1447537441152511297ULL},
        {{8, 2048, 64, 16, 32, 2, 2, 2, 2, 1, 1, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 11143260261456369483ULL},
        {{4, 1, 128, 32, 33, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 13505348819493316753ULL},
        {{4, 128, 16, 64, 65, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 1291288448410129275ULL},
        {{1, 3, 128, 7, 7, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 680889412827105467ULL},
        {{4, 512, 1024, 64, 128, 3, 3, 4, 4, 0, 0, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 6913695312013753133ULL},
        {{1, 3, 32, 28, 28, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "01001000001000000000000001000000000000", 7656011872163909678ULL},
        {{4, 1, 8, 14, 14, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 1187259275349915030ULL},
        {{8, 3072, 2048, 14, 28, 2, 2, 2, 2, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 9735750219243194252ULL},
        {{1, 48, 512, 14, 15, 2, 2, 1, 1, 1, 1, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 2288715016244803930ULL},
        {{4, 2048, 8192, 7, 7, 3, 3, 4, 4, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 8153041468133330910ULL},
        {{32, 1, 64, 32, 64, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 4348294300816062654ULL},
        {{1, 96, 256, 32, 32, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 4155833762521676684ULL},
        {{2, 384, 512, 56, 112, 3, 3, 1, 1, 0, 0, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 9622526669674959206ULL},
        {{4, 8, 16, 14, 15, 2, 2, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 11987554959695891558ULL},
        {{2, 3, 256, 32, 33, 2, 2, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 10439108469542622472ULL},
        {{4, 512, 32, 14, 15, 3, 3, 1, 1, 1, 1, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 1273986946525946428ULL},
        {{2, 128, 128, 64, 64, 2, 2, 1, 1, 1, 1, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 13649105386772226885ULL},
        {{4, 8, 128, 56, 57, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5075226413487509773ULL},
        {{2, 4, 8, 7, 14, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "01101000001000000000000101000000000000", 13135013253954246514ULL},
        {{1, 128, 256, 16, 17, 7, 7, 1, 1, 0, 0, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 14908067630905618437ULL},
        {{32, 8192, 512, 28, 29, 2, 2, 2, 2, 0, 0, 1, 1, 32, 0}, "fp16", "110010111011010111011100111110001010100111111110", 15365161680650166212ULL},
        {{1, 32, 256, 14, 14, 2, 2, 4, 4, 0, 0, 1, 1, 4, 0}, "fp16", "110010111011010111011100111110001010100111111110", 8225495986019705500ULL},
        {{2, 128, 256, 13, 26, 7, 7, 2, 2, 3, 3, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 17739238932797864714ULL},
        {{1, 256, 32, 7, 14, 3, 3, 4, 4, 1, 1, 1, 1, 2, 0}, "bf16", "11111110101101010101000111110011001010", 11723206858753865730ULL},
        {{8, 16, 16, 28, 29, 2, 2, 4, 4, 1, 1, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 16827379505343344014ULL},
        {{2, 1536, 2048, 16, 32, 1, 1, 2, 2, 0, 0, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 2227198013046682495ULL},
        {{32, 256, 2048, 16, 17, 2, 2, 2, 2, 0, 0, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 2708107544725355533ULL},
        {{4, 96, 1024, 8, 9, 2, 2, 2, 2, 0, 0, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 13185954792820891273ULL},
        {{8, 128, 64, 14, 14, 2, 2, 1, 1, 0, 0, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 9972950177334767371ULL},
        {{8, 256, 16, 8, 9, 5, 5, 1, 1, 2, 2, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 13106126091040182229ULL},
        {{2, 24, 64, 7, 14, 3, 3, 4, 4, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5094739863615560730ULL},
        {{2, 96, 128, 8, 16, 3, 3, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12412821227816929307ULL},
        {{1, 512, 8192, 13, 13, 1, 1, 1, 1, 0, 0, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 1956266904244004818ULL},
        {{1, 64, 64, 28, 56, 1, 1, 2, 2, 0, 0, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 3485659570312522743ULL},
        {{32, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 16216616487909856681ULL},
        {{8, 32, 256, 64, 128, 3, 3, 4, 4, 0, 0, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 13785977926387967617ULL},
        {{32, 1024, 1024, 13, 26, 3, 3, 2, 2, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 14837751078183738868ULL},
        {{4, 128, 8, 32, 33, 3, 3, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 10451777560729271836ULL},
        {{2, 256, 128, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 2, 0}, "bf16", "11111110101101010101000111110011001010", 1314824820097960054ULL},
        {{1, 128, 8192, 32, 64, 1, 1, 2, 2, 0, 0, 1, 1, 32, 0}, "fp16", "000010100000000000000000000000000000100100000100", 287995788953649829ULL},
        {{32, 256, 4096, 7, 8, 1, 1, 1, 1, 0, 0, 1, 1, 32, 0}, "fp16", "110010111011010111011100111110001010100111111110", 15062461836541835194ULL},
        {{4, 32, 8, 56, 57, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 10804527818903942430ULL},
        {{32, 128, 256, 32, 64, 7, 7, 2, 2, 0, 0, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 7816448304948520698ULL},
        {{1, 512, 2048, 64, 64, 5, 5, 1, 1, 0, 0, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 8093589135319602109ULL},
        {{1, 128, 256, 64, 64, 2, 2, 2, 2, 0, 0, 1, 1, 32, 0}, "fp16", "000010100000000000000000000000000000100100000100", 7101192514271215695ULL},
        {{4, 256, 8, 16, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 17851015749022255345ULL},
        {{2, 96, 16, 28, 28, 7, 7, 1, 1, 0, 0, 1, 1, 2, 0}, "bf16", "11111110101101010101000111110011001010", 7597495591215325234ULL},
        {{2, 16, 64, 14, 14, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 342209556189694786ULL},
        {{1, 256, 128, 13, 14, 7, 7, 1, 1, 3, 3, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 2569867302824402984ULL},
        {{8, 32, 8, 32, 64, 2, 2, 2, 2, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 15964179820536371950ULL},
        {{32, 192, 512, 56, 112, 5, 5, 2, 2, 2, 2, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 18038044600213997351ULL},
        {{2, 128, 512, 32, 33, 3, 3, 1, 1, 1, 1, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12975899787068866229ULL},
        {{8, 512, 512, 8, 16, 2, 2, 2, 2, 1, 1, 1, 1, 32, 0}, "fp16", "110010111011010111011100111110001010100111111110", 18370881820750511144ULL},
        {{4, 24, 256, 28, 28, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5129285256627437105ULL},
        {{32, 4, 8, 16, 17, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "01101000001000000000000101000000000000", 5909346261071823661ULL},
        {{1, 1, 64, 13, 26, 5, 5, 1, 1, 2, 2, 1, 1, 1, 0}, "bf16", "01001000001000000000000001000000000000", 9266426150692969502ULL},
        {{1, 384, 128, 32, 33, 7, 7, 2, 2, 3, 3, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 14516001033390173408ULL},
        {{4, 64, 256, 56, 56, 5, 5, 1, 1, 2, 2, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 15319656670155505371ULL},
        {{2, 192, 2048, 64, 64, 1, 1, 2, 2, 0, 0, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 3089459974543100121ULL},
        {{2, 96, 16, 13, 13, 2, 2, 4, 4, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 5035159651878551485ULL},
        {{1, 256, 8192, 14, 14, 2, 2, 1, 1, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 9216217459613358213ULL},
        {{4, 48, 256, 32, 32, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 5965371741962377880ULL},
        {{8, 24, 16, 14, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12256835250205099201ULL},
        {{4, 512, 256, 8, 9, 7, 7, 4, 4, 3, 3, 1, 1, 8, 0}, "bf16", "11111110101101010101000111110011001010", 9838521445339622483ULL},
        {{8, 8, 128, 56, 57, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 3719187088872861832ULL},
        {{2, 32, 128, 28, 56, 3, 3, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 2888797551985891552ULL},
        {{32, 32, 16, 56, 112, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 7835991828794973566ULL},
        {{4, 256, 64, 28, 56, 5, 5, 1, 1, 2, 2, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 13923934107824244717ULL},
        {{8, 32, 1024, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 32, 0}, "fp16", "000000100000000000000000000000000000100100000100", 6463400932796751384ULL},
        {{8, 32, 256, 7, 7, 1, 1, 2, 2, 0, 0, 1, 1, 32, 0}, "bf16", "01001000001000000000000001000000000000", 7242608743289186922ULL},
        {{1, 48, 32, 7, 7, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0}, "bf16", "11111110101101010101000111110011001010", 4659707656730690384ULL},
        {{4, 4, 256, 64, 128, 1, 1, 2, 2, 0, 0, 1, 1, 4, 0}, "bf16", "01001000001000000000000001000000000000", 9193674822336698092ULL},
        {{1, 512, 512, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 5345730280526928162ULL},
        {{4, 3, 8, 28, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0}, "bf16", "01001000001000000000000001000000000000", 11696395420621233011ULL},
        {{2, 32, 64, 56, 57, 3, 3, 1, 1, 1, 1, 1, 1, 2, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12257129632427669998ULL},
        {{1, 2048, 64, 16, 32, 1, 1, 2, 2, 0, 0, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 7755247820773987960ULL},
        {{32, 4, 256, 56, 56, 5, 5, 4, 4, 2, 2, 1, 1, 4, 0}, "fp16", "000000100000000000000000000000000000100100000100", 6382698291903133546ULL},
        {{8, 48, 32, 13, 14, 5, 5, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 7232566629924025427ULL},
        {{8, 384, 256, 64, 65, 3, 3, 2, 2, 0, 0, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 2601992296029641605ULL},
        {{1, 3072, 1024, 56, 112, 3, 3, 4, 4, 0, 0, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 10091619005735339709ULL},
        {{2, 512, 256, 56, 57, 7, 7, 1, 1, 3, 3, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 11915484183359747652ULL},
        {{2, 16, 256, 64, 128, 2, 2, 4, 4, 0, 0, 1, 1, 4, 0}, "bf16", "01101000001000000000000101000000000000", 17229078115463290829ULL},
        {{2, 4, 256, 56, 56, 5, 5, 1, 1, 2, 2, 1, 1, 4, 0}, "fp16", "000000100000000000000000000000000000100100000100", 16458803812069716088ULL},
        {{4, 128, 512, 16, 32, 5, 5, 1, 1, 0, 0, 1, 1, 8, 0}, "fp16", "110010111011010111011100111110001010100111111110", 7745195504338854674ULL},
        {{8, 48, 16, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 10358657177058103610ULL},
        {{32, 1, 16, 28, 56, 2, 2, 1, 1, 0, 0, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 11193841023121439129ULL},
        {{32, 128, 256, 32, 32, 1, 1, 2, 2, 0, 0, 1, 1, 1, 0}, "fp16", "110010111011010111011100111110001010100111111110", 12119514635849637661ULL},
        {{1, 3, 256, 32, 64, 5, 5, 4, 4, 2, 2, 1, 1, 1, 0}, "fp16", "000000100000000000000000000000000000100100000100", 16302614877795632352ULL},
        {{8, 24, 64, 56, 56, 5, 5, 1, 1, 2, 2, 1, 1, 8, 0}, "bf16", "01001000001000000000000001000000000000", 13891716814748113848ULL},
        {{32, 2048, 256, 8, 16, 3, 3, 1, 1, 1, 1, 1, 1, 32, 0}, "bf16", "11111110101101010101000111110011001010", 2563382062886012261ULL},
        {{8, 256, 256, 13, 26, 3, 3, 1, 1, 0, 0, 1, 1, 4, 0}, "bf16", "11111110101101010101000111110011001010", 2102470665146322511ULL},
        {{4, 4, 128, 16, 32, 5, 5, 1, 1, 2, 2, 1, 1, 1, 0}, "fp16", "000010100000000000000000000000000000100100000100", 10336992352981135856ULL},
    };
    return s_rows;
}

/// A plan in full (Gfx942ConvWgradPlan.serialize): servedMatrix()[row] with the
/// instance-th catalog instance of the row's dtype.
struct FullPlan
{
    size_t row;
    size_t instance;
    std::vector<int64_t> serialized;
};

inline const std::vector<FullPlan>& fullPlans()
{
    static const std::vector<FullPlan> s_plans{
        {0, 1, {0, 0, 1, 0, 0, 1, 0, 0, 5, 1, 1, 1024, 0, 1, 2, 42, 2, 28, 28, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 28, 28, 64, 64, 64, 576, 1568, 50176, 1792, 64, 50176, 1792, 64, 576, 192, 64, 613566757, 5, 613566757, 5, 1431655766, 2, 1, 6, 1, 5, 1568, 1}},
        {25, 4, {0, 1, 1, 13107200, 1, 3, 0, 13107200, 2, 0, 3, 50, 8, 1, 128, 0, 1, 2, 43, 1, 16, 64, 128, 128, 5, 5, 1, 2, 2, 2, 1, 1, 1, 16, 32, 128, 128, 128, 3200, 512, 65536, 4096, 128, 131072, 8192, 128, 3200, 640, 128, 1, 4, 1, 5, -1717986918, 3, 1, 7, 8, 50, 13107200, 512, 1, 2, 4, 50, 32, 1, 256, 3, -1, 2, 5, 128, 3200, 13107200, 819200, 1}},
        {0, 0, {0, 1, 121, 1179648, 1, 3, 0, 1179648, 2, 0, 3, 5, 1, 121, 512, 0, 1, 2, 43, 2, 28, 28, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 28, 28, 64, 64, 64, 576, 1568, 50176, 1792, 64, 50176, 1792, 64, 576, 192, 64, 613566757, 5, 613566757, 5, 1431655766, 2, 1, 6, 1, 5, 1179648, 64, 121, 2, 4, 9, 16, 1, 256, 3, -1, 2, 5, 64, 576, 1179648, 73728, 1}},
        {44, 28, {0, 0, 1, 2988, 2, 3, 0, 1452, 4, 1536, 1452, 3, 0, 1, 11, 1, 1, 256, 0, 1, 3, 14, 2, 13, 16, 13, 16, 3, 3, 3, 624, 48, 3, 624, 48, 3, 1, 2, 6, 1, 1, 1024, 3, -1, 4, 2, 1, 3, 2, 4, 2, 1, 1, 256, 4, -1, 2, 5, 3, 121, 1452, 726, 1}},
    };
    return s_plans;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_test_vectors
