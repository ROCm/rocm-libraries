// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// clang-format off
// GENERATED test data, do not edit: projects/hipdnn/tools/IngestorGenerator/tools/
// make_conv_dgrad_aot_test_vectors.py. The shipped catalog's KMD metadata, and the
// launch plans of the rocKE adapter rocke/library/builders/common/
// convolution_backward_data.py (conv_dgrad_aot_plan) on synthetic problems.

#include <array>
#include <cstdint>
#include <vector>

namespace hip_kernel_provider::kernel_ingestor_engine::dgrad_test_vectors
{

/// N, C, K, Hi, Wi, Y, X, sH, sW, pH, pW, dH, dW, groups.
using ProblemValues = std::array<int64_t, 14>;

/// One catalog instance: its dtype and its KMD fields as name=value;..., those at
/// their KMD default_value (DEFAULT_FIELDS) left out.
struct CatalogInstance
{
    const char* dtype;
    const char* fields;
};

/// The KMD fields that hold strings; every other one is an int.
inline constexpr std::array<const char*, 6> STRING_FIELDS{"dtype", "pipeline", "epilogue", "instance_id", "layout", "direct_variant"};

/// The KMD fields with a default_value, as name=value;...
inline constexpr const char* DEFAULT_FIELDS = "kernel_family=0;direct_variant=none;filter_h=0;filter_w=0;stride_h=0;stride_w=0;pad_h=0;pad_w=0;dilation_h=0;dilation_w=0;cpg=0;kpg=0;block_w=0;block_waves=0;block_h=0;block_q=0;block_groups=0;fold_k32=0;waves_k=0;waves_q=0;persistent_grid=0;runtime_k_loop=0;ch_per_lane=0;dot2=0;mfma=0;prefetch_rows=0;w_fold=0;k_atoms=0;m_tiles=0;dgrad_weights_lds=0;lds_only_sync=0;lds_pad=0;row_exit=0;stage_out=0;waves_per_eu=0;xcd_tiles=0;stage_rows=0";

inline const std::vector<CatalogInstance>& catalogInstances()
{
    static const std::vector<CatalogInstance> s_instances{
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=04629ba7d1c86cefa5456c3da1578be739fc4de2;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=24;kpg=24;block_h=32;block_q=16;block_groups=1;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;row_exit=1;xcd_tiles=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=05d40e7f24cd5f86aa19cb8be9cb32d13e10e4bf;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=8;block_h=14;mfma=1;prefetch_rows=2;w_fold=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=1fbdf59f1ca66dd2b20d111d9d4a15314a3b35c7;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=4;block_h=4;mfma=1;prefetch_rows=2;w_fold=4"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=20a3c62a31db35e4474d91262709297c2c5b0aae;layout=NHWC;kernel_family=2;direct_variant=transpose_rtc;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=4;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=20e77afd13a6161a6816af1289aed3b7ee2ae09a;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=27cceeeb434ca6b520aa6a6f0f5b14a9dc66248a;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=16;block_waves=2;block_h=16;ch_per_lane=2"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=4;vector_size_c=4;lds_k_outer=1;max_sub_gemms=1024;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=1;tap_outer_k=0;uniform_k_decode=1;instance_id=2dc7849f05b051a7fda06cb95152a8dc96b36f4f;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=2f421a3d9f8a228aec682cf4dce22e6399112607;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=32;tile_n=64;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=1;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=36dcb35645ab2792dd68ba9c2607e16037de9998;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=256;tile_n=16;tile_k=32;warp_m=4;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=3f70c5005059746a0608266f92e81f1ec9f72c2b;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=40af49c4830e34b6d9247f84552fc4df9a7b8095;layout=NHWC;kernel_family=2;direct_variant=transpose;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1;cpg=4;kpg=320"},
        {"bf16", "dtype=bf16;tile_m=128;tile_n=32;tile_k=64;warp_m=4;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=41d5659c6e438002cc69efdd33d9435f5919f17c;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=48a2bd9f7f6dce5ae68cbe2bffd6d186b1412902;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=16;kpg=16;block_h=8;block_q=16;block_groups=1;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;lds_pad=8;waves_per_eu=4;xcd_tiles=1"},
        {"bf16", "dtype=bf16;tile_m=16;tile_n=32;tile_k=64;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=54cc7c7b820dd94d56ffe3d0ac06f145d25a9704;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=128;tile_k=16;warp_m=1;warp_n=4;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=1;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=5ed0b5c0f3f5f817934da0082ad9486e063196a4;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=256;tile_n=16;tile_k=64;warp_m=8;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=62982b7d4f1436e5f033c98db4a47a14ab8e5b82;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=67540410f7fb0a18eb8004e50c0bea6aee01b00d;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=8;kpg=8;block_h=8;block_q=16;block_groups=4;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;lds_pad=8;waves_per_eu=4;xcd_tiles=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=695b772f111279f3a2fde00c065cf09cee30da16;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_mfma;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=320;block_h=8;block_q=16;block_groups=1;fold_k32=1;waves_k=2;waves_q=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=6aa40cc61a21714c5bb069afe307efacaef1b445;layout=NHWC;kernel_family=2;direct_variant=reorganize;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1;cpg=4;kpg=320;fold_k32=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=79ef8136c719c5b99fa4e3b3d6d3c0197bb93cd8;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=12;block_waves=2;block_h=12;ch_per_lane=2"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=84878d56f38c0d73b85e3c0d364b900c54f03619;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad;filter_h=3;filter_w=3;stride_h=2;stride_w=2;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=16;block_waves=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=a124d947a78624688ea5e5fc7ebc47eb3d7bb2c6;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_4c;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=4;block_q=8;block_groups=16;dgrad_weights_lds=1;stage_rows=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=a9d895ffec01432cd97b3e877c7e2822c0e2674d;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=4;block_h=32;block_q=16;block_groups=2;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;row_exit=1;waves_per_eu=4;xcd_tiles=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=b76f0e4a814d8153131cdb149cb6182fb2bbf0e8;layout=NHWC;kernel_family=1;direct_variant=dgrad_mfma_rtc;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;block_h=16;block_q=16;block_groups=1;fold_k32=1;waves_k=2;waves_q=1;k_atoms=10;m_tiles=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=bd305ca05ed6ddad6898ba03dda081a3c2eb2c2b;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=4;block_waves=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=c71504e4b87afbb138808025d8f62e59a3ceae18;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_mfma;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=320;block_h=16;block_q=16;block_groups=1;fold_k32=1;waves_k=2;waves_q=1"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=cf065c211485c075c5802563c48a87c0cc0812a7;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=4;block_h=8;mfma=1;prefetch_rows=2;w_fold=4"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=cf484fffe8f544bff41be0f8841e70b40713a969;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=8;block_h=16;mfma=1;prefetch_rows=2;w_fold=2"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=e11b398162f6290ebadfff75080606ccee4600d8;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=24;kpg=24;block_h=8;block_q=16;block_groups=1;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;xcd_tiles=1"},
        {"bf16", "dtype=bf16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=e7cc6cbf140dab6d786a31ade6caf2f3f56ca64f;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=f11271ffbdbaf88028e5a45cf51624d4b9604414;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=5;filter_w=5;stride_h=1;stride_w=1;pad_h=2;pad_w=2;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=4;block_h=7;mfma=1;prefetch_rows=2;w_fold=4"},
        {"bf16", "dtype=bf16;tile_m=32;tile_n=32;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=f32af229853a2365e208362b0ffb249afa7b8e23;layout=NHWC"},
        {"bf16", "dtype=bf16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=fa216da1ad2cca814b511377b34b05698a09c4e9;layout=NHWC;kernel_family=2;direct_variant=reorganize_rtc;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1;fold_k32=1"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=02f0c62ad6e6f601a78c19cbb3e99a6947c12ef8;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=128;tile_k=16;warp_m=1;warp_n=4;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=1;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=0b77a6a55143c7d7942b925e1a37f557c1e6676b;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=64;tile_k=16;warp_m=1;warp_n=1;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=1;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=131db8ecab82246dc39cb2a21b5dfe455605af2d;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=15d137c2b010a57d15afb9566f4e13401e302c5e;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=4;block_waves=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=1c8c4a774e918b6b51021a3e2249f19144a20ba5;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=4;block_h=8;mfma=1;prefetch_rows=2;w_fold=4"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=2556e6b9962ca80a6dc4a9477873d97dbaa12d7b;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=4;block_h=32;block_q=16;block_groups=2;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;row_exit=1;waves_per_eu=4;xcd_tiles=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=2a625799d20f45c4c4472b2b0f741be98de1147d;layout=NHWC;kernel_family=2;direct_variant=transpose_rtc;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=2dd320bebdb9cb3a72727903795774f887ff0b9d;layout=NHWC;kernel_family=2;direct_variant=reorganize_rtc;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1;fold_k32=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=36efb5911d7e6d856095bb354ccce3c1b7487474;layout=NHWC;kernel_family=2;direct_variant=reorganize;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1;cpg=4;kpg=320;fold_k32=1"},
        {"fp16", "dtype=fp16;tile_m=32;tile_n=32;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=4be2470e4bc21ecba63f7f278a17132d99244272;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=557e618829c373c0eea84fb1c21bf59f01a19b1c;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=8;block_h=14;mfma=1;prefetch_rows=2;w_fold=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=57899fce0c177748b1ce430a82b7a96d1fa568b5;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_mfma;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=320;block_h=8;block_q=16;block_groups=1;fold_k32=1;waves_k=2;waves_q=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=57ddc5837b7d52357eab5eff8eb07ea5ae894ba1;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=16;block_waves=2;block_h=16;ch_per_lane=2"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=635104d6b7c6ecc790ea6b0ee93ca3525128fde4;layout=NHWC;kernel_family=1;direct_variant=dgrad_mfma_rtc;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;block_h=16;block_q=16;block_groups=1;fold_k32=1;waves_k=2;waves_q=1;k_atoms=10;m_tiles=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=638e0cd9904466628aecea8f3dac058134a7c407;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=8;kpg=8;block_h=8;block_q=16;block_groups=4;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;lds_pad=8;waves_per_eu=4;xcd_tiles=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=6a7613fbe5d9b1d93ac51b965323984a948f456e;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=8;block_h=16;mfma=1;prefetch_rows=2;w_fold=2"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=7c35dc34639630004b39056b969fbaa6497dab17;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=24;kpg=24;block_h=8;block_q=16;block_groups=1;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;xcd_tiles=1"},
        {"fp16", "dtype=fp16;tile_m=256;tile_n=16;tile_k=64;warp_m=8;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=compv3;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=829b4a2c61860edcab5ef19641011793a218d3f5;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=8a492f432d8b08f2ba109734b6b7a8787eb43f34;layout=NHWC;kernel_family=2;direct_variant=transpose;filter_h=3;filter_w=3;dilation_h=1;dilation_w=1;cpg=4;kpg=320"},
        {"fp16", "dtype=fp16;tile_m=256;tile_n=16;tile_k=32;warp_m=4;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=compv4;epilogue=default;vector_size_a=8;vector_size_b=1;vector_size_c=1;lds_k_outer=0;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=8fe5362ebc548b5c801b325871994d5972efc33a;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=900eb82d34f6c0a84e3bec09406483e5c7872fba;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=5;filter_w=5;stride_h=1;stride_w=1;pad_h=2;pad_w=2;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=4;block_h=7;mfma=1;prefetch_rows=2;w_fold=4"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=9639da93807b62864ea56426c7b9a590ded79f94;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=12;block_waves=2;block_h=12;ch_per_lane=2"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=a4493a83b0c202c91aa97f4a78a00d3e35982392;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=16;kpg=16;block_h=8;block_q=16;block_groups=1;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;lds_pad=8;waves_per_eu=4;xcd_tiles=1"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=a7ee63fca0f0c4c4f01f414937713af7d2d113da;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad;filter_h=3;filter_w=3;stride_h=2;stride_w=2;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_w=16;block_waves=1"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=4;vector_size_c=4;lds_k_outer=1;max_sub_gemms=1024;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=1;tap_outer_k=0;uniform_k_decode=1;instance_id=ad2fb0f03794bde133db847c0ee3218c40b3acdb;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=64;tile_k=64;warp_m=2;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=compv3;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=adb412abbc72ce6291c06164f0a1a93438c2e56d;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=b1af6379648a03765345e045370abe6e16c6f660;layout=NHWC;kernel_family=1;direct_variant=depthwise_dgrad_win;filter_h=7;filter_w=7;stride_h=1;stride_w=1;pad_h=3;pad_w=3;dilation_h=1;dilation_w=1;cpg=1;kpg=1;block_waves=4;block_h=4;mfma=1;prefetch_rows=2;w_fold=4"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=bbc06688749af687b1ef2ee4ed985c5455e589b9;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_mfma;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=320;block_h=16;block_q=16;block_groups=1;fold_k32=1;waves_k=2;waves_q=1"},
        {"fp16", "dtype=fp16;tile_m=128;tile_n=32;tile_k=64;warp_m=4;warp_n=1;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=bc7598631946124f12faeeecee695b69fc99e1f9;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=ccfe2a3bb438d953919fcaee0bb44a3957ede11a;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_4c;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=4;kpg=4;block_q=8;block_groups=16;dgrad_weights_lds=1;stage_rows=1"},
        {"fp16", "dtype=fp16;tile_m=64;tile_n=64;tile_k=16;warp_m=1;warp_n=2;warp_tile_m=32;warp_tile_n=32;warp_tile_k=16;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=4;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=dec5c39e15676d7fd13bf787f384efdb02226aac;layout=NHWC"},
        {"fp16", "dtype=fp16;tile_m=0;tile_n=0;tile_k=0;warp_m=0;warp_n=0;warp_tile_m=0;warp_tile_n=0;warp_tile_k=0;wave_size=64;pipeline=direct;epilogue=direct;vector_size_a=0;vector_size_b=0;vector_size_c=0;lds_k_outer=0;max_sub_gemms=0;grouped=0;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=0;instance_id=e143f20bd98679203b497a1007e214bcf8845b0a;layout=NHWC;kernel_family=1;direct_variant=grouped_dgrad_fused;filter_h=3;filter_w=3;stride_h=1;stride_w=1;pad_h=1;pad_w=1;dilation_h=1;dilation_w=1;cpg=24;kpg=24;block_h=32;block_q=16;block_groups=1;prefetch_rows=2;dgrad_weights_lds=1;lds_only_sync=1;row_exit=1;xcd_tiles=1"},
        {"fp16", "dtype=fp16;tile_m=16;tile_n=32;tile_k=64;warp_m=1;warp_n=2;warp_tile_m=16;warp_tile_n=16;warp_tile_k=32;wave_size=64;pipeline=mem;epilogue=cshuffle;vector_size_a=8;vector_size_b=8;vector_size_c=8;lds_k_outer=1;max_sub_gemms=1024;grouped=1;dy_halo=0;dy_halo_setprio=0;dy_halo_kouter_pad=0;halo_max_wo=0;patch=0;tap_outer_k=0;uniform_k_decode=1;instance_id=e5f3d3ffe2ea99a27d60abc613ed64e9ac03f89b;layout=NHWC"},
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
        {{2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 14521796285760906053ULL},
        {{2, 32, 48, 15, 15, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 5919308098412073959ULL},
        {{4, 64, 128, 28, 28, 1, 1, 2, 2, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 11375062202049306733ULL},
        {{4, 64, 128, 28, 28, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 7621388465388356278ULL},
        {{2, 128, 256, 32, 32, 2, 2, 2, 2, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 6048319156374263658ULL},
        {{2, 3, 64, 64, 64, 4, 4, 4, 4, 0, 0, 1, 1, 1}, "fp16", "000000000000000001010000100000000", 8123284296992326073ULL},
        {{2, 3, 128, 224, 224, 16, 16, 16, 16, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 4709888661699129337ULL},
        {{2, 3, 64, 30, 30, 4, 4, 5, 5, 0, 0, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 16134292456470007616ULL},
        {{1, 3, 32, 64, 64, 7, 7, 2, 2, 3, 3, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 18251899096056221740ULL},
        {{1, 16, 32, 31, 29, 7, 7, 4, 4, 3, 3, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 13187875067389339114ULL},
        {{1, 24, 40, 20, 20, 3, 3, 1, 1, 2, 2, 2, 2, 1}, "fp16", "111000000100000001010000010010101", 10742294397661573286ULL},
        {{1, 16, 24, 17, 13, 3, 3, 3, 2, 2, 1, 2, 1, 1}, "fp16", "111000000100000001010000010010101", 11598405932873598062ULL},
        {{2, 32, 64, 16, 16, 3, 3, 2, 2, 2, 2, 2, 2, 1}, "fp16", "111000000100000001010000010010101", 6343835196291234912ULL},
        {{2, 32, 64, 16, 16, 3, 3, 2, 2, 2, 2, 2, 2, 4}, "fp16", "111000000100000001010000010010101", 4698794984989523189ULL},
        {{1, 16, 32, 19, 23, 3, 3, 1, 1, 1, 1, 3, 2, 1}, "fp16", "111000000100000001010000010010101", 5192792234700594519ULL},
        {{1, 16, 32, 15, 15, 3, 3, 4, 4, 1, 1, 2, 2, 1}, "fp16", "111000000100000001010000010010101", 4358831637230666474ULL},
        {{2, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 4910127608032209550ULL},
        {{2, 64, 64, 32, 96, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 2605886948415533024ULL},
        {{2, 64, 64, 32, 97, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 10125462358199759900ULL},
        {{2, 128, 128, 16, 64, 5, 5, 1, 1, 2, 2, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 2431351133584156713ULL},
        {{1, 128, 64, 4, 25600, 1, 11, 1, 1, 0, 5, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 17563390241902160741ULL},
        {{2, 192, 128, 17, 17, 1, 7, 1, 1, 0, 3, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 15311134282581064066ULL},
        {{2, 192, 128, 17, 17, 7, 1, 1, 1, 3, 0, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 5098059685916796131ULL},
        {{16, 256, 256, 768, 768, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 8862252309343964986ULL},
        {{3, 128, 128, 1024, 1024, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 10264744237778550717ULL},
        {{1, 8, 320, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100010001010000010010101", 14629083909742731582ULL},
        {{2, 16, 1280, 9, 9, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 16806015423231579299ULL},
        {{1, 4, 320, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "000000000001010001010000000100000", 14684258831156533405ULL},
        {{2, 4, 320, 48, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000000000100000101000001010000000", 17903234792486379395ULL},
        {{2, 8, 1280, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "fp16", "000000000000000001010000000000000", 6746660109139834167ULL},
        {{1, 12, 320, 20, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000000000100000100000001000000000", 7061670433196158609ULL},
        {{1, 16, 320, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100010001010000010010101", 17032733194822149154ULL},
        {{1, 20, 320, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 10183949976702911024ULL},
        {{1, 16, 288, 40, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 17463746283113545544ULL},
        {{2, 8, 8, 2, 2, 3, 3, 2, 2, 1, 1, 1, 1, 8}, "fp16", "000000000000000000000001000000000", 18101718830546137951ULL},
        {{8, 96, 96, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "bf16", "100010011101011100000000000011010", 8053890058110076927ULL},
        {{4, 768, 768, 4, 4, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 1019115582378243361ULL},
        {{2, 128, 128, 16, 19, 7, 7, 1, 1, 3, 3, 1, 1, 128}, "bf16", "011000000000000000000000001100000", 12172856965367136209ULL},
        {{1, 144, 144, 4, 4, 7, 7, 1, 1, 3, 3, 1, 1, 144}, "bf16", "011000000000000000000000001100000", 13941207937144174709ULL},
        {{8, 24, 24, 28, 28, 7, 7, 1, 1, 3, 3, 1, 1, 24}, "bf16", "011000000000000000000000001100000", 7862690215657859763ULL},
        {{1, 64, 64, 28, 31, 7, 7, 1, 1, 3, 3, 1, 1, 64}, "bf16", "011000000000000000000000001100000", 14119883747423902542ULL},
        {{1, 24, 24, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "bf16", "000001000000000000010000100000000", 8462393224355181579ULL},
        {{1, 144, 144, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 144}, "bf16", "000001000000000000010000100000000", 1900653966683749997ULL},
        {{1, 1024, 1024, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 64}, "bf16", "000010011101011100000000000001010", 15885183272040150266ULL},
        {{1, 256, 256, 28, 31, 3, 3, 1, 1, 1, 1, 1, 1, 16}, "bf16", "000010011101011100000000000001010", 16981270163392397305ULL},
        {{2, 256, 256, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 2884795920333422186ULL},
        {{2, 64, 64, 112, 115, 3, 3, 1, 1, 1, 1, 1, 1, 8}, "bf16", "000010011101011110000000000001010", 16125287013576179865ULL},
        {{16, 96, 7680, 112, 112, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "bf16", "000000000100000100000000000000000", 12254965277990714390ULL},
        {{16, 16, 1280, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "bf16", "000000000100000101000001010000000", 10889136072185976456ULL},
        {{16, 24, 24, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "bf16", "000001000000000000010000100000000", 11043421527508962475ULL},
        {{2, 24, 24, 7, 10, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "bf16", "000001000000000000010000100000000", 11663798128609367683ULL},
        {{8, 192, 192, 112, 112, 3, 3, 2, 2, 1, 1, 1, 1, 192}, "bf16", "000000000000000000001000000000000", 11794920941958402548ULL},
        {{1, 96, 96, 112, 115, 3, 3, 2, 2, 1, 1, 1, 1, 96}, "bf16", "000000000000000000001000000000000", 17404334588123142393ULL},
        {{1, 16, 16, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "bf16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{2, 8, 8, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "bf16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 64, 64, 28, 31, 3, 3, 1, 1, 1, 1, 1, 1, 16}, "bf16", "000000000000000000000100000000000", 4851150513786445178ULL},
        {{4, 96, 96, 112, 115, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "bf16", "000000000000000000000010000000000", 5705018084329983319ULL},
        {{16, 128, 1024, 16, 19, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "bf16", "000000000100000100000000000000000", 1483496612612624951ULL},
        {{16, 160, 1280, 14, 17, 3, 3, 1, 1, 1, 1, 1, 1, 8}, "bf16", "000000000100000100000000000000000", 685542436004799765ULL},
        {{1, 8, 8, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 8}, "bf16", "000001000000000000010000100000000", 1222465704554865300ULL},
        {{2, 24, 24, 7, 7, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "bf16", "000001000000000000010000100000000", 15934076091925497833ULL},
        {{8, 32, 2560, 4, 7, 3, 3, 1, 1, 1, 1, 1, 1, 8}, "bf16", "000000000100000101000001010000000", 462022645488449001ULL},
        {{1, 192, 15360, 16, 19, 3, 3, 1, 1, 1, 1, 1, 1, 48}, "bf16", "000000000100000101000001010000000", 3676649550469688401ULL},
        {{2, 384, 384, 112, 115, 7, 7, 1, 1, 3, 3, 1, 1, 384}, "bf16", "011000000000000000000000001100000", 3340482334738801852ULL},
        {{4, 96, 96, 14, 17, 7, 7, 1, 1, 3, 3, 1, 1, 96}, "bf16", "011000000000000000000000001100000", 2412725583747051973ULL},
        {{16, 144, 144, 14, 17, 7, 7, 1, 1, 3, 3, 1, 1, 144}, "bf16", "011000000000000000000000001100000", 7286063977615179082ULL},
        {{8, 384, 384, 112, 115, 7, 7, 1, 1, 3, 3, 1, 1, 384}, "bf16", "011000000000000000000000001100000", 4956633203625730247ULL},
        {{8, 72, 72, 14, 17, 3, 3, 1, 1, 1, 1, 1, 1, 3}, "bf16", "100010011101011100000000000011010", 7239271369142290046ULL},
        {{16, 1152, 1152, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 48}, "bf16", "100010011101011100000000000011010", 5278165487791371649ULL},
        {{4, 384, 384, 4, 4, 5, 5, 1, 1, 2, 2, 1, 1, 384}, "bf16", "000000000000000000000000000000100", 5670113071860614732ULL},
        {{4, 8, 8, 64, 64, 5, 5, 1, 1, 2, 2, 1, 1, 8}, "bf16", "000000000000000000000000000000100", 16368238642233544534ULL},
        {{16, 144, 144, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 144}, "fp16", "000100000000100000000100000000000", 13383136520722673298ULL},
        {{2, 384, 384, 4, 4, 3, 3, 1, 1, 1, 1, 1, 1, 384}, "fp16", "000100000000100000000100000000000", 3027806138094197470ULL},
        {{1, 192, 192, 112, 112, 7, 7, 1, 1, 3, 3, 1, 1, 192}, "fp16", "000010000010000100000000001000000", 10957554060454941055ULL},
        {{8, 144, 144, 4, 7, 7, 7, 1, 1, 3, 3, 1, 1, 144}, "fp16", "000010000010000100000000001000000", 2378353978643459281ULL},
        {{1, 8, 8, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "fp16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{8, 256, 256, 16, 19, 3, 3, 1, 1, 1, 1, 1, 1, 64}, "fp16", "000001000000000000000000000001000", 12605511649377250648ULL},
        {{1, 24, 24, 56, 56, 7, 7, 1, 1, 3, 3, 1, 1, 24}, "fp16", "000010000010000100000000001000000", 7587477745216181435ULL},
        {{16, 128, 128, 4, 4, 7, 7, 1, 1, 3, 3, 1, 1, 128}, "fp16", "000010000010000100000000001000000", 1665862155997925744ULL},
        {{2, 8, 640, 14, 17, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "fp16", "000000000001010001010000000100000", 3658910991995079176ULL},
        {{16, 192, 15360, 7, 7, 3, 3, 1, 1, 1, 1, 1, 1, 48}, "fp16", "000000000001010001010000000100000", 6696529941786485317ULL},
        {{8, 96, 96, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 96}, "fp16", "000100000000100000000100000000000", 17794975297707061431ULL},
        {{2, 192, 192, 28, 31, 3, 3, 1, 1, 1, 1, 1, 1, 192}, "fp16", "000100000000100000000100000000000", 14288211499252301241ULL},
        {{8, 512, 20480, 28, 28, 3, 3, 1, 1, 1, 1, 1, 1, 64}, "fp16", "111000000100010001010000010010101", 6422897544523377383ULL},
        {{1, 4096, 16384, 7, 10, 3, 3, 1, 1, 1, 1, 1, 1, 256}, "fp16", "111000000100000001010000010010101", 14962556954359871483ULL},
        {{4, 1024, 1024, 112, 112, 3, 3, 1, 1, 1, 1, 1, 1, 128}, "fp16", "111000000100001001010000010010101", 18188433883184194846ULL},
        {{16, 32, 32, 32, 35, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "fp16", "111000000100001001010000010010101", 15621302001599268214ULL},
        {{2, 192, 192, 14, 14, 7, 7, 1, 1, 3, 3, 1, 1, 192}, "fp16", "000010000010000100000000001000000", 15235793847617774655ULL},
        {{4, 64, 64, 14, 17, 7, 7, 1, 1, 3, 3, 1, 1, 64}, "fp16", "000010000010000100000000001000000", 4843053461919593329ULL},
        {{1, 96, 96, 16, 19, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "fp16", "111000000100000001010000010010101", 5651114833788462635ULL},
        {{4, 24, 24, 4, 7, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 16958524666572567248ULL},
        {{16, 24, 24, 64, 64, 5, 5, 1, 1, 2, 2, 1, 1, 24}, "fp16", "000000000000000000001000000000000", 8000941950612022828ULL},
        {{4, 384, 384, 4, 4, 5, 5, 1, 1, 2, 2, 1, 1, 384}, "fp16", "000000000000000000001000000000000", 5670113071860614732ULL},
        {{2, 384, 384, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 384}, "fp16", "000100000000100000000100000000000", 9157557582117902100ULL},
        {{4, 24, 24, 56, 59, 3, 3, 1, 1, 1, 1, 1, 1, 24}, "fp16", "000100000000100000000100000000000", 4537215409046111195ULL},
        {{16, 16, 16, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010010010010101", 14933459299687260563ULL},
        {{1, 32, 32, 7, 10, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 6655372056766268298ULL},
        {{16, 8, 8, 16, 19, 3, 3, 2, 2, 1, 1, 1, 1, 8}, "fp16", "000000000000000000000001000000000", 2580030097452302304ULL},
        {{2, 16, 16, 112, 115, 3, 3, 2, 2, 1, 1, 1, 1, 16}, "fp16", "000000000000000000000001000000000", 3486429352116463708ULL},
        {{4, 16, 16, 56, 56, 7, 7, 1, 1, 3, 3, 1, 1, 16}, "fp16", "000010000010000100000000001000000", 2184163152020797081ULL},
        {{4, 192, 192, 28, 31, 7, 7, 1, 1, 3, 3, 1, 1, 192}, "fp16", "000010000010000100000000001000000", 419088894018994894ULL},
        {{1, 64, 5120, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 16}, "fp16", "000000000001010001010000000100000", 1511584381463945094ULL},
        {{2, 192, 15360, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 48}, "fp16", "000000000001010001010000000100000", 15235810914660296136ULL},
        {{8, 64, 64, 112, 112, 3, 3, 1, 1, 1, 1, 1, 1, 16}, "fp16", "000001000000000000000000000001000", 12556603976926616956ULL},
        {{8, 4, 4, 112, 112, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 72, 72, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 3}, "fp16", "111000000100000011010000010010101", 16218432207418355991ULL},
        {{2, 768, 768, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "fp16", "111000000100000011010000010010101", 14428222671586594016ULL},
        {{2, 512, 512, 64, 65, 5, 5, 4, 4, 2, 2, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 11183639234909730804ULL},
        {{8, 1024, 256, 56, 56, 3, 3, 2, 2, 1, 1, 1, 1, 32}, "fp16", "111000000100000001010000010010101", 4515639263845703240ULL},
        {{2, 8, 512, 28, 56, 5, 5, 4, 4, 2, 2, 1, 1, 2}, "fp16", "000000000000000001010000000000000", 16719331784421570146ULL},
        {{1, 16, 256, 7, 8, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 3766629684500295001ULL},
        {{2, 32, 256, 14, 28, 1, 1, 1, 1, 0, 0, 1, 1, 32}, "bf16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{2, 512, 512, 7, 14, 1, 1, 2, 2, 0, 0, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 4929179512745175373ULL},
        {{8, 3, 64, 8, 9, 1, 1, 2, 2, 0, 0, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 15264007064393875913ULL},
        {{2, 4, 256, 13, 26, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000000100100000100000000000000000", 1198255866161552509ULL},
        {{32, 128, 16, 13, 14, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 17100012277204295362ULL},
        {{8, 4096, 512, 14, 28, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "fp16", "111000000100000001010000010010101", 5082532698096970927ULL},
        {{1, 8, 256, 16, 17, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 16566825957014003647ULL},
        {{1, 32, 32, 32, 32, 2, 2, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 8723255279782184253ULL},
        {{2, 384, 512, 56, 112, 3, 3, 1, 1, 0, 0, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 12124659264185514378ULL},
        {{4, 8, 16, 14, 15, 2, 2, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 6746496835114145722ULL},
        {{2, 3, 256, 32, 33, 2, 2, 1, 1, 0, 0, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 12857702123221333232ULL},
        {{4, 512, 32, 14, 15, 3, 3, 1, 1, 1, 1, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 6691717765376775634ULL},
        {{2, 128, 128, 64, 64, 2, 2, 1, 1, 1, 1, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 1743666875412152996ULL},
        {{4, 8, 128, 56, 57, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 10326415331287010150ULL},
        {{2, 4, 8, 7, 14, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000000100100000100000000000000000", 4835990217010942441ULL},
        {{1, 128, 256, 16, 17, 7, 7, 1, 1, 0, 0, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 5981878874774847094ULL},
        {{32, 8192, 512, 28, 29, 2, 2, 2, 2, 0, 0, 1, 1, 32}, "fp16", "111000000100000001010000010010101", 6153489156014007533ULL},
        {{1, 32, 256, 14, 14, 2, 2, 4, 4, 0, 0, 1, 1, 4}, "fp16", "111000000100000001010000010010101", 10101967774230812604ULL},
        {{2, 128, 256, 13, 26, 7, 7, 2, 2, 3, 3, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 722688819609563857ULL},
        {{1, 256, 32, 7, 14, 3, 3, 4, 4, 1, 1, 1, 1, 2}, "bf16", "000010011101011100000000000001010", 10380637644797874291ULL},
        {{8, 16, 16, 28, 29, 2, 2, 4, 4, 1, 1, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 7830485791536114413ULL},
        {{2, 1536, 2048, 16, 32, 1, 1, 2, 2, 0, 0, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 17315144095826213794ULL},
        {{32, 256, 2048, 16, 17, 2, 2, 2, 2, 0, 0, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 3454049200979876160ULL},
        {{4, 96, 1024, 8, 9, 2, 2, 2, 2, 0, 0, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 5085139469904061987ULL},
        {{8, 128, 64, 14, 14, 2, 2, 1, 1, 0, 0, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 18142715903060935ULL},
        {{8, 256, 16, 8, 9, 5, 5, 1, 1, 2, 2, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 2921407980567851534ULL},
        {{2, 24, 64, 7, 14, 3, 3, 4, 4, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 13768441931897981023ULL},
        {{2, 96, 128, 8, 16, 3, 3, 1, 1, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 18078995647159474247ULL},
        {{1, 512, 8192, 13, 13, 1, 1, 1, 1, 0, 0, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 13385983720308151999ULL},
        {{1, 64, 64, 28, 56, 1, 1, 2, 2, 0, 0, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 2594168677867979348ULL},
        {{32, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000010011101111100000000000001010", 13311937223169332263ULL},
        {{8, 32, 256, 64, 128, 3, 3, 4, 4, 0, 0, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 9408455756694657991ULL},
        {{32, 1024, 1024, 13, 26, 3, 3, 2, 2, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 11394594079866208969ULL},
        {{4, 128, 8, 32, 33, 3, 3, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 9334755045068334869ULL},
        {{2, 256, 128, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "bf16", "000010011101011100000000000001010", 16826193393432260224ULL},
        {{1, 128, 8192, 32, 64, 1, 1, 2, 2, 0, 0, 1, 1, 32}, "fp16", "000000000000000001010000000000000", 15079543715773418097ULL},
        {{32, 256, 4096, 7, 8, 1, 1, 1, 1, 0, 0, 1, 1, 32}, "fp16", "111000000100000001010000010010101", 3643600204244142522ULL},
        {{4, 32, 8, 56, 57, 1, 1, 2, 2, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 14210931279106889927ULL},
        {{32, 128, 256, 32, 64, 7, 7, 2, 2, 0, 0, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 18240583787536129915ULL},
        {{1, 512, 2048, 64, 64, 5, 5, 1, 1, 0, 0, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 4358026353191524349ULL},
        {{1, 128, 256, 64, 64, 2, 2, 2, 2, 0, 0, 1, 1, 32}, "fp16", "000000000000000001010000000000000", 2659137068530221166ULL},
        {{4, 256, 8, 16, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 16160646696509887708ULL},
        {{2, 96, 16, 28, 28, 7, 7, 1, 1, 0, 0, 1, 1, 2}, "bf16", "000010011101011100000000000001010", 2054604132139380458ULL},
        {{2, 16, 64, 14, 14, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 3510289651361026152ULL},
        {{1, 256, 128, 13, 14, 7, 7, 1, 1, 3, 3, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 10643771397495552960ULL},
        {{8, 32, 8, 32, 64, 2, 2, 2, 2, 0, 0, 1, 1, 1}, "bf16", "000010111101011100000000000001010", 17220534802758478069ULL},
        {{32, 192, 512, 56, 112, 5, 5, 2, 2, 2, 2, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 1168254010439927800ULL},
        {{2, 128, 512, 32, 33, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 7601927715584441227ULL},
        {{8, 512, 512, 8, 16, 2, 2, 2, 2, 1, 1, 1, 1, 32}, "fp16", "111000000100000001010000010010101", 2097746237663927965ULL},
        {{4, 24, 256, 28, 28, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 5935090421257924690ULL},
        {{32, 4, 8, 16, 17, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000000000100000100000000000000000", 4161171563774994085ULL},
        {{1, 1, 64, 13, 26, 5, 5, 1, 1, 2, 2, 1, 1, 1}, "bf16", "000000000100000100000000000000000", 36359642394672511ULL},
        {{1, 384, 128, 32, 33, 7, 7, 2, 2, 3, 3, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 7514045125654305706ULL},
        {{4, 64, 256, 56, 56, 5, 5, 1, 1, 2, 2, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 16013583231250563431ULL},
        {{2, 192, 2048, 64, 64, 1, 1, 2, 2, 0, 0, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 10124782967553870702ULL},
        {{2, 96, 16, 13, 13, 2, 2, 4, 4, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 14509125405054950689ULL},
        {{1, 256, 8192, 14, 14, 2, 2, 1, 1, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 11687009334407963532ULL},
        {{4, 48, 256, 32, 32, 1, 1, 2, 2, 0, 0, 1, 1, 1}, "bf16", "000010111101011100000000000001010", 17733326794550491544ULL},
        {{8, 24, 16, 14, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 8641994005486314535ULL},
        {{4, 512, 256, 8, 9, 7, 7, 4, 4, 3, 3, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 915509085294563495ULL},
        {{8, 8, 128, 56, 57, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 7776415821545617879ULL},
        {{2, 32, 128, 28, 56, 3, 3, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 16026166972335381912ULL},
        {{32, 32, 16, 56, 112, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 13059764095889196695ULL},
        {{4, 256, 64, 28, 56, 5, 5, 1, 1, 2, 2, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 5107238605314250766ULL},
        {{8, 32, 1024, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 32}, "fp16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{8, 32, 256, 7, 7, 1, 1, 2, 2, 0, 0, 1, 1, 32}, "bf16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{1, 48, 32, 7, 7, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000010111101011100000000000001010", 18208658640951671210ULL},
        {{4, 4, 256, 64, 128, 1, 1, 2, 2, 0, 0, 1, 1, 4}, "bf16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{1, 512, 512, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 14500882347770620453ULL},
        {{4, 3, 8, 28, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000000000100000100000000000000000", 8637303268722323045ULL},
        {{2, 32, 64, 56, 57, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 15955307361979888142ULL},
        {{1, 2048, 64, 16, 32, 1, 1, 2, 2, 0, 0, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 10047239247226208843ULL},
        {{32, 4, 256, 56, 56, 5, 5, 4, 4, 2, 2, 1, 1, 4}, "fp16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{8, 48, 32, 13, 14, 5, 5, 1, 1, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 6885091201073536622ULL},
        {{8, 384, 256, 64, 65, 3, 3, 2, 2, 0, 0, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 16715107338896670918ULL},
        {{1, 3072, 1024, 56, 112, 3, 3, 4, 4, 0, 0, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 17803601207632841756ULL},
        {{2, 512, 256, 56, 57, 7, 7, 1, 1, 3, 3, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 8032540684224954754ULL},
        {{2, 16, 256, 64, 128, 2, 2, 4, 4, 0, 0, 1, 1, 4}, "bf16", "000000000100000100000000000000000", 4177071379426644899ULL},
        {{2, 4, 256, 56, 56, 5, 5, 1, 1, 2, 2, 1, 1, 4}, "fp16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{4, 128, 512, 16, 32, 5, 5, 1, 1, 0, 0, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 10990561858706469550ULL},
        {{8, 48, 16, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 2461539634219521675ULL},
        {{32, 1, 16, 28, 56, 2, 2, 1, 1, 0, 0, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 9369005688330787433ULL},
        {{32, 128, 256, 32, 32, 1, 1, 2, 2, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 10194536260745119704ULL},
        {{1, 3, 256, 32, 64, 5, 5, 4, 4, 2, 2, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 10404363242702310557ULL},
        {{8, 24, 64, 56, 56, 5, 5, 1, 1, 2, 2, 1, 1, 8}, "bf16", "000000000100000100000000000000000", 17859792293705871699ULL},
        {{32, 2048, 256, 8, 16, 3, 3, 1, 1, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 9186460386168837410ULL},
        {{8, 256, 256, 13, 26, 3, 3, 1, 1, 0, 0, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 4760974818292557707ULL},
        {{4, 4, 128, 16, 32, 5, 5, 1, 1, 2, 2, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 7004919857250416360ULL},
        {{8, 32, 64, 32, 32, 5, 5, 2, 2, 0, 0, 1, 1, 4}, "fp16", "111000000100000001010000010010101", 16087698224383364136ULL},
        {{4, 768, 512, 7, 14, 5, 5, 1, 1, 2, 2, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 14541697428441586652ULL},
        {{8, 1, 128, 28, 56, 3, 3, 2, 2, 0, 0, 1, 1, 1}, "fp16", "000000000000000001010000000000000", 986388036109327251ULL},
        {{32, 8, 16, 7, 14, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 14445263622167292093ULL},
        {{4, 96, 1024, 7, 7, 1, 1, 2, 2, 0, 0, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 2467026513863377437ULL},
        {{1, 1024, 256, 7, 8, 1, 1, 1, 1, 0, 0, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 530093531200105736ULL},
        {{8, 768, 256, 13, 13, 1, 1, 1, 1, 0, 0, 1, 1, 32}, "fp16", "111000000100000001010000010010101", 7117781233317702203ULL},
        {{2, 128, 256, 7, 7, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "bf16", "000010011101011100000000000001010", 6584676157274976877ULL},
        {{1, 96, 256, 64, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 17278234895758922734ULL},
        {{4, 4, 64, 56, 56, 7, 7, 2, 2, 3, 3, 1, 1, 1}, "bf16", "000000000100000100000000000000000", 8230766771889996117ULL},
        {{2, 192, 16, 16, 32, 3, 3, 1, 1, 1, 1, 1, 1, 2}, "fp16", "111000000100000001010000010010101", 14453316641542803806ULL},
        {{1, 1, 128, 16, 16, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "bf16", "000000000100000100000000000000000", 11260270804935252342ULL},
        {{32, 384, 128, 14, 14, 2, 2, 2, 2, 0, 0, 1, 1, 4}, "fp16", "111000000100000001010000010010101", 16714325122967488643ULL},
        {{2, 128, 32, 13, 13, 1, 1, 1, 1, 0, 0, 1, 1, 1}, "fp16", "111000000100000001010000110010101", 3376789260735270298ULL},
        {{32, 64, 2048, 32, 64, 3, 3, 4, 4, 1, 1, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 13928446541120019079ULL},
        {{2, 32, 128, 14, 14, 2, 2, 2, 2, 1, 1, 1, 1, 8}, "bf16", "000000000100000100000000000000000", 3212684790563104744ULL},
        {{2, 256, 128, 64, 64, 3, 3, 2, 2, 0, 0, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 8798021018238949562ULL},
        {{2, 1, 256, 8, 9, 3, 3, 4, 4, 0, 0, 1, 1, 1}, "bf16", "000000000100000100000000000000000", 15072081946235142565ULL},
        {{4, 96, 64, 7, 8, 5, 5, 4, 4, 2, 2, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 10190857946226078966ULL},
        {{2, 384, 64, 13, 13, 3, 3, 2, 2, 1, 1, 1, 1, 4}, "bf16", "000010011101011100000000000001010", 14550139956391516942ULL},
        {{1, 1024, 2048, 16, 32, 3, 3, 4, 4, 1, 1, 1, 1, 32}, "bf16", "000010011101011100000000000001010", 9663637552681882908ULL},
        {{2, 512, 1024, 32, 33, 7, 7, 1, 1, 3, 3, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 336076453888067510ULL},
        {{2, 128, 512, 64, 64, 2, 2, 2, 2, 1, 1, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 17469230232808535134ULL},
        {{32, 2, 512, 32, 32, 2, 2, 1, 1, 0, 0, 1, 1, 2}, "fp16", "000000000000000000000000000000000", 14695981039346656037ULL},
        {{1, 96, 4096, 32, 33, 3, 3, 1, 1, 0, 0, 1, 1, 32}, "bf16", "000000000100000100000000000000000", 6993111198806359193ULL},
        {{2, 128, 256, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 8}, "bf16", "000010011101011100000000000001010", 15348049495537387966ULL},
        {{1, 384, 64, 28, 56, 3, 3, 2, 2, 0, 0, 1, 1, 8}, "fp16", "111000000100000001010000010010101", 10677001414089170514ULL},
        {{2, 16, 32, 56, 56, 3, 3, 2, 2, 1, 1, 1, 1, 1}, "fp16", "111000000100000001010000010010101", 11506357105983696993ULL},
    };
    return s_rows;
}

/// A plan in full (ConvDgradAotPlan.serialize): servedMatrix()[row] with the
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
        {34, 23, {0, 0, 0, 1, 0, 1, 1, 1, 2, 64, 0, 1, 2, -1, -1, -1, -1, -1, -1, 14, 2, 2, 2, 1, 1, 8, 8, 8, 8, 8, 8, 32, 16, 8, 0, 0}},
        {37, 1, {0, 0, 0, 1, 0, 1, 1, 2, 4, 512, 0, 1, 2, -1, -1, -1, -1, -1, -1, 14, 2, 16, 19, 16, 19, 128, 128, 128, 38912, 2432, 128, 38912, 2432, 128, 0, 0}},
        {25, 13, {0, 138240, 2, 4, 0, 46080, 5, 46080, 92160, 3, 3, 4, 9, 5, 8, 64, 1, -1, 4, -1, -1, -1, -1, -1, -1, 2, 8, 320, 0, 0, 4, 4, 90, 1, 1, 64, 4, -1, 5, -1, -1, -1, -1, -1, -1, 2, 8, 320, 0, 0, 0, 2, 2, 1, 2, 128, 0, 5, 2, -1, -1, -1, -1, -1, -1, 14, 1, 32, 32, 32, 32, 1, 320, 8, 327680, 10240, 320, 8192, 256, 8, 0, 0}},
        {55, 21, {0, 0, 0, 1, 0, 2, 4, 1, 4, 128, 0, 1, 2, -1, -1, -1, -1, -1, -1, 14, 4, 28, 31, 28, 31, 16, 64, 64, 55552, 1984, 64, 55552, 1984, 64, 0, 0}},
        {35, 0, {0, 0, 0, 1, 0, 2, 1, 4, 8, 64, 0, 1, 2, -1, -1, -1, -1, -1, -1, 14, 8, 14, 14, 14, 14, 4, 96, 96, 18816, 1344, 96, 18816, 1344, 96, 0, 0}},
        {27, 11, {0, 115200, 2, 4, 0, 23040, 5, 23040, 92160, 3, 1, 3, 9, 5, 4, 64, 1, -1, 4, -1, -1, -1, -1, -1, -1, 0, 0, 0, 2, 3, 90, 1, 1, 64, 4, -1, 5, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 2, 4, 1, 8, 128, 0, 5, 2, -1, -1, -1, -1, -1, -1, 14, 1, 64, 64, 64, 64, 1, 320, 4, 1310720, 20480, 320, 16384, 256, 4, 0, 0}},
        {0, 0, {0, 120, 1, 3, 0, 120, 1, 0, 0, 7, 1, 1, 256, 0, 1, 2, -1, -1, -1, -1, -1, -1, 37, 2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 14, 14, 64, 64, 392, 64, 576, 12544, 896, 64, 576, 192, 64, 12544, 896, 64, 613566757, 4, 613566757, 4, 7, 1, 1, 0, 30, 0, 7, 1, 392, 576, 14, 14, 1, 1, 3, 3, -1, -1, 1, 0, 1, 0, 1, 0, 1, 0, 576, 1, 6, 1431655766, 2, 1314785907, 8, 613566757, 4}},
        {4, 0, {0, 240, 1, 3, 0, 240, 1, 0, 0, 72, 1, 1, 256, 0, 1, 2, -1, -1, -1, -1, -1, -1, 37, 2, 32, 16, 256, 256, 2, 1, 2, 1, 0, 0, 1, 1, 1, 16, 16, 256, 256, 1024, 256, 512, 65536, 4096, 256, 512, 256, 256, 131072, 4096, 256, 1, 5, 1, 4, 16, 4, 2, 0, 60, 0, 9, 4, 544, 256, 17, 16, 0, 0, 1, 1, -1, -1, 2, 0, 1, 0, 2, 0, 1, 0, 256, 36, 9, 4, 544, 256, 17, 16, 0, 0, 1, 1, -1, -1, 2, 1, 1, 0, 2, 1, 1, 0, 256, 1, 8, 1, 0, -505290270, 9, 1, 4, 1, 8, 1, 0, -505290270, 9, 1, 4}},
        {3, 24, {0, 120, 1, 3, 0, 120, 1, 0, 0, 49, 1, 1, 256, 0, 1, 2, -1, -1, -1, -1, -1, -1, 37, 4, 28, 28, 64, 128, 1, 1, 1, 1, 0, 0, 1, 1, 1, 28, 28, 64, 128, 3136, 64, 128, 100352, 3584, 128, 64, 64, 64, 50176, 1792, 64, 613566757, 5, 613566757, 5, 49, 1, 1, 0, 30, 0, 49, 1, 3136, 128, 28, 28, 0, 0, 1, 1, -1, -1, 1, 0, 1, 0, 1, 0, 1, 0, 128, 1, 7, 1, 0, 1314785907, 10, 613566757, 5}},
        {4, 24, {0, 120, 1, 3, 0, 120, 1, 0, 0, 64, 1, 1, 256, 0, 1, 2, -1, -1, -1, -1, -1, -1, 37, 2, 32, 16, 256, 256, 2, 1, 2, 1, 0, 0, 1, 1, 1, 16, 16, 256, 256, 1024, 256, 512, 65536, 4096, 256, 512, 256, 256, 131072, 4096, 256, 1, 5, 1, 4, 16, 4, 1, 0, 30, 0, 8, 8, 512, 256, 16, 16, 0, 0, 1, 1, -1, -1, 2, 0, 1, 0, 2, 0, 1, 0, 256, 1, 8, 1, 0, 1, 8, 1, 4}},
        {2, 0, {1, 120, 1, 3, 0, 120, 1, 0, 0, 13, 1, 1, 256, 0, 1, 2, -1, -1, -1, -1, -1, -1, 37, 4, 28, 28, 64, 128, 1, 1, 2, 2, 0, 0, 1, 1, 1, 14, 14, 64, 128, 3136, 64, 128, 25088, 1792, 128, 64, 64, 64, 50176, 1792, 64, 613566757, 5, 613566757, 5, 49, 1, 1, 0, 30, 0, 13, 1, 784, 128, 14, 14, 0, 0, 1, 1, -1, -1, 2, 0, 2, 0, 2, 0, 2, 0, 128, 1, 7, 1, 0, 1314785907, 8, 613566757, 4}},
        {2, 24, {1, 120, 1, 3, 0, 120, 1, 0, 0, 13, 1, 1, 256, 0, 1, 2, -1, -1, -1, -1, -1, -1, 37, 4, 28, 28, 64, 128, 1, 1, 2, 2, 0, 0, 1, 1, 1, 14, 14, 64, 128, 3136, 64, 128, 25088, 1792, 128, 64, 64, 64, 50176, 1792, 64, 613566757, 5, 613566757, 5, 49, 1, 1, 0, 30, 0, 13, 1, 784, 128, 14, 14, 0, 0, 1, 1, -1, -1, 1, 0, 1, 0, 2, 0, 2, 0, 128, 1, 7, 1, 0, 1314785907, 8, 613566757, 4}},
        {23, 4, {0, 360, 1, 3, 0, 360, 3, 0, 0, 221184, 1, 1, 128, 0, 1, 2, 0, 1811939328, -1, -1, 0, 1811939328, 37, 6, 768, 768, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 768, 768, 256, 256, 3538944, 256, 2304, 150994944, 196608, 256, 2304, 768, 256, 150994944, 196608, 256, 1431655766, 10, 1431655766, 10, 55296, 4, 1, 0, 30, 0, 55296, 4, 3538944, 2304, 768, 768, 1, 1, 3, 3, -1, -1, 1, 0, 1, 0, 1, 0, 1, 0, 2304, 1, 8, 1431655766, 2, -954437176, 20, 1431655766, 10, 0, 0, 221184, 1, 1, 128, 0, 1, 2, 1811939328, 1811939328, -1, -1, 1811939328, 1811939328, 37, 6, 768, 768, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 768, 768, 256, 256, 3538944, 256, 2304, 150994944, 196608, 256, 2304, 768, 256, 150994944, 196608, 256, 1431655766, 10, 1431655766, 10, 55296, 4, 1, 120, 30, 0, 55296, 4, 3538944, 2304, 768, 768, 1, 1, 3, 3, -1, -1, 1, 0, 1, 0, 1, 0, 1, 0, 2304, 1, 8, 1431655766, 2, -954437176, 20, 1431655766, 10, 0, 0, 147456, 1, 1, 128, 0, 1, 2, 3623878656LL, 1207959552, -1, -1, 3623878656LL, 1207959552, 37, 4, 768, 768, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, 768, 768, 256, 256, 2359296, 256, 2304, 150994944, 196608, 256, 2304, 768, 256, 150994944, 196608, 256, 1431655766, 10, 1431655766, 10, 36864, 4, 1, 240, 30, 0, 36864, 4, 2359296, 2304, 768, 768, 1, 1, 3, 3, -1, -1, 1, 0, 1, 0, 1, 0, 1, 0, 2304, 1, 8, 1431655766, 2, -954437176, 20, 1431655766, 10}},
    };
    return s_plans;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::dgrad_test_vectors
