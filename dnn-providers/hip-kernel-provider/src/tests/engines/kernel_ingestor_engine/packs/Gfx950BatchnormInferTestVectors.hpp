// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// clang-format off
// GENERATED test data, do not edit: projects/hipdnn/tools/IngestorGenerator/tools/
// make_bn_aot_test_vectors.py. The shipped catalog's KMD metadata, and the launch
// plans of the rocKE adapter rocke/library/builders/common/batchnorm.py
// (batchnorm_aot_plan) on a fixed problem set.

#include <array>
#include <cstdint>
#include <vector>

namespace hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_infer_test_vectors
{

/// Op, layout, N, C, H, W, dtype, out_dtype, stat_form, running, saved (the codes of
/// OP_NAMES, LAYOUT_NAMES, DTYPE_NAMES, OUT_NAMES, STAT_NAMES).
using ProblemValues = std::array<int64_t, 11>;

inline constexpr std::array<const char*, 3> OP_NAMES{"infer", "fwd_train", "bwd"};
inline constexpr std::array<const char*, 2> LAYOUT_NAMES{"NCHW", "NHWC"};
inline constexpr std::array<const char*, 3> DTYPE_NAMES{"fp16", "bf16", "fp32"};
inline constexpr std::array<const char*, 2> OUT_NAMES{"same", "fp32"};
inline constexpr std::array<const char*, 2> STAT_NAMES{"var_eps", "inv_var"};

/// The co-resident CTA capacity every read-once plan below assumes.
inline constexpr int64_t RO_CAPACITY = 2048;

/// One catalog instance: its dtype, its rocKE kernel label and its KMD fields as
/// name=value;... in KMD order.
struct CatalogInstance
{
    const char* dtype;
    const char* label;
    const char* fields;
};

/// The KMD fields that hold strings; every other one is an int.
inline constexpr std::array<const char*, 7> STRING_FIELDS{"dtype", "kernel_family", "mode", "role", "layout", "out_dtype", "instance_id"};

inline const std::vector<CatalogInstance>& catalogInstances()
{
    static const std::vector<CatalogInstance> s_instances{
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b1024_v8_u4_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=7df0c0eb06339c3717f14acdcd02b983419d0b76;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b1024_v8_u4_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=cff30e1aeac65d9c3bceadd46a4c1ebe3ab9308b;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v1_u4_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=363a1f5bfc29e51bf0b2421ea2d328f7a6e6f59b;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v1_u4_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=ed7ec09e864b06f74b4a914e8dd7588732d225eb;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v8_u2_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=5b97956e9e500e124cdf13a2a2340ed5c3b565dd;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v8_u2_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=8b2ec38dddcdcda3e531aabecc1d487124f29260;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b256_v8_u2_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=32ee4567af5a83d5faa028b8b4eba406c53ee9ac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_fwd_f16_N1C2H1W1_b512_v8_cpb2_dyn", "dtype=fp16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=6d6e022d12f62bdd800a8fd50891f6367fe8bce9;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_fwd_f16_N1C2H1W1_b512_v8_cpb2_dyn_of32", "dtype=fp16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=e77ad247ee7ec91363c713c23a3a6301ddb9a035;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=aae8ae6d8d6921707765e8bb7326bbd6784a6ee0;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=f6e299eb4cc8ada42693c107bd124263215a0fff;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=37f71c560f1fd8baff180e78e75e3223d7f507b5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=01b29a897c02c3d1ae8f0e6160b73cc50ccd96e1;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=67febc943a2226575a3c6c3e3753c6683d2fd6e8;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=685fb413d2d5ac9eb92c033d272b230acd2e6d8e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=09977e906d9f2f37c57bc90da5624b079a07ca31;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=199e1a1ad135778a111995856689708dec051637;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b84538b8458626449e06fac9a1340a4d8e824647;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=cae3667ff2c793116e6b76028b2873d592ffcdc4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=b61b7fe75633278ccfd008fab75b7ca76314f000;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=9fbab030e37dc923a5f1ab03a81ddef67c12b508;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=5a975c6fa23c9390b90cea1c640e0be78740ff9c;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b246e34f1464f2e4b54b77524b1c65d3a9682135;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e88e60f2e3a3e2ba23979d24535786aacbd9b42b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=abf73a2f62bc9734cb66eb22f72b9b0046bbed78;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=237f7a40970514ca02a55719a406a447f4feb1e7;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=7e3c440b035b61e4b47215090e492dc70abd01ab;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=25c23797966d304fe9fe4ef81c075996b1350cb9;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=08e1503be620544d7f30391a3c54e858b62d8ac6;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a3fc8008923c715ccb21c1b577c408fe62cf7d80;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=2ca439e23044f6058b3900d4fbcb13f182456b8e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=07d2a830b95e518defd22e6d8e61875b3f9d38c9;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=f3402e423c1467c0df71b4a9b0648d2a70602cac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=ed6f21163177e1dae6724a769530bea86270e061;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e8996908f516603d9bb34891ad79fe7814059272;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=c135261fefe314937263d411b5852294258b02da;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=844f4dc49170b3878991ac4973a862226b8437ae;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=c9ac6547f211c2517b79c7cc4c0be41ad32744ed;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=6570042629a06df0b40d966f42901cd001b28385;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b1024_v8_u4_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=db50ff5220463ac862bd62b373d111f37fcd9f6c;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b1024_v8_u4_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=a573d63d1fb35f60a3e6a4d63788c74a9d9f3c9d;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v1_u4_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=1b509bbb92cb926c9d3b43bfa7bd4f6edb6cf508;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v1_u4_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=4df58fae73b56a6d3460d5f5116d41a53a0d3cf6;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v8_u2_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=f936163cf6c3d6dc0e149c6efdbdf719360334f3;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v8_u2_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=deb9a42938f0694f73ca1fc43e6f5e350b4683ad;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b256_v8_u2_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=44dfcc134af4598d8cfca70e849909af08cba62a;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_fwd_bf16_N1C2H1W1_b512_v8_cpb2_dyn", "dtype=bf16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=039b496bfa304213634da519f89937edebdb6cea;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_fwd_bf16_N1C2H1W1_b512_v8_cpb2_dyn_of32", "dtype=bf16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=a315ec3b72f34086ac87c09e7b357b9daef6cdec;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=9cebebdee82e723101403b6d00868101cc886cf2;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=23356466d56ba353015f0a373c85b51617cf243b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=3c3d4d639866cbd36de30f36eb97a194e8d25805;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1ababaa864535f722b39b25ee168af0e0485e178;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=960e286543839ca23548cd418525e5c923971fe6;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1d90797d21761819a7c9bca3b12248f024d3eb53;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=f2f6de8c426239397dd2f4edde1f439cddd517d4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=d089324f1413be0c91e733efb0e73803322411e5;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=d989628165d7398a4fda3ee6ba5f02b509f456f2;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=315759389c71f5a2c9fa72e0965d9516284b986f;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=fd9fd031f5b4bb48175bbe31e56a5bd7a25ea40b;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=5d903bb748820f018f7b50d2407a5e1cdcf6ceab;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=81fda0251ac2f8cb38a0d1d16460a8568382df1b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e74f70a268fcbd1455443796904dc15e6c1913b5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b5cbc6778594f4480a8cf7b6a4acb349b7ee07a3;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1338cb315a38c1e3544d5d9edd6cb704d872bcac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=d531a797b67f1624cb85700f089d38ae4233fae2;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=6f08dee4102891df170f21cfe949491d56ca2b4b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a4396f7164c0c5c81db7737a33d7a14597c3cb78;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7fc7012661ccfb64ba19377272d262f99ccfc29e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=61e65d4c37162f48af65772d2c1f0ec265401094;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=ef2747cd56e0e92acaa9d7028967da694b6711ce;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=0b2b4ee5904026a93a1e88801af61224e81d5cd5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=4e1b40736fa9a4c530042df1d22e23d86e7a62db;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=bfcdbbab397c4edd0a53c043cab72a2e64b39fc5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=190bbcd14363eab98ea795c0915e56ad429e18a4;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=0fe9f693c504e3c5de10f05a783187c6b2c4e603;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=a73946acd28b5bef2a1ca27bc4c22e6f5ba982f7;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=542aa7e6b5d9c364a1a655e8f57530e3a995542c;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=cdc0d0fdb66b8e03f4f3faeb35b3f8aa95d85284;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b128_v2_u4_al_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=af02f8f8f9d553b2b3690315af13bd19f7399366;block_size=128;vec=2;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b128_v4_u2_al_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=b6a18b76b53c9bdc74d6b25af26cf56fd2f00e93;block_size=128;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b256_v4_u2_al_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=62352a7c66cd67d2bed7630818bfdfdd009715c1;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b512_v4_u1_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=aadc37f980aa7ca6dc132ed152c9569efc44d5b5;block_size=512;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=1;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N1C1H1W1_b1024_v2_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=449212457a8a42840e5cfe648369b626ec2e03f9;block_size=1024;vec=2;channels_per_block=1;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N1C1H1W1_b1024_v4_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=5796d83145ddbfb5ce35fed0177bedf624637a55;block_size=1024;vec=4;channels_per_block=1;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N8C1H1W1_b1024_v4_ng8_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=6590bf22efa9f573a1ff24c92bfda80eb05b715a;block_size=1024;vec=4;channels_per_block=1;n_groups=8;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N8C2H1W1_b512_v2_cpb2_ng8_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=a88314ddc2105ca062f621bd2d37d410be68abb6;block_size=512;vec=2;channels_per_block=2;n_groups=8;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=97c20204fad0f061dfa310764ef984c99ec32d4d;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=9622d2407ab4c4c39ae5ad7b60ac268085cf172c;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=299cdb6584712abf803f8e84266df68ed0ccb32e;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=806a4a291e3487de7b62897f831754d2739c14f9;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=0f552b9b2dd06ec7a640d33b6617ab0ac4f77243;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b057486b2243166fbb3854a7eb5c17437d33df66;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7297231a0dd357fde0b218bef51fb3a0be9c0d63;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=57819223aefe702b868ee396e0b847687a235aaf;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=98e542f4ba616995d5ce0d32cbc92b492e101940;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e598ec6fc6b28802acf98baac214cd0d755f148b;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7203f64734f13d887bcc4251d825e1a554e93bf0;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=1c7f5a711852164f07a68962400db726c828e81d;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=68d31bc5e75722abb28cd958b779fc3ef2552c96;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=785902a598a1650aab732f06ca9a3440fc22a219;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=276e57c4fb50c80817965333566e38c1d8d62175;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0"},
    };
    return s_instances;
}

/// The helper kernels a primary instance's plans launch, by label, in launch order
/// (statistics pre-pass kernels, then reduce halves); instance is the index into
/// catalogInstances() order of the instance's own dtype.
struct HelperRow
{
    const char* dtype;
    size_t instance;
    const char* helpers;
};

inline const std::vector<HelperRow>& helperRows()
{
    static const std::vector<HelperRow> s_rows{
    };
    return s_rows;
}

/// The kernel arguments of a kernel kind, in ABI order.
struct ArgOrderRow
{
    const char* kernelFamily;
    const char* mode;
    const char* role;
    const char* args;
};

inline const std::vector<ArgOrderRow>& argOrderRows()
{
    static const std::vector<ArgOrderRow> s_rows{
        {"bwd", "bwd", "main", "X;dY;Scale;Mean;InvStd;dX;dScale;dBias;N;C;H;W"},
        {"dyn", "infer", "main", "X;Gamma;Beta;Y;Mean;VarOrInvVar;N;C;H;W;eps;inv_var"},
        {"dyn", "train", "main", "X;Gamma;Beta;Y;RunningMeanIn;RunningVarIn;RunningMeanOut;RunningVarOut;SavedMean;SavedInvStd;N;C;H;W;eps;momentum"},
        {"flat", "infer", "main", "X;Gamma;Beta;Y;Mean;VarOrInvVar;N;C;H;W;eps;inv_var"},
        {"mcw", "bwd", "main", "X;dY;Scale;Mean;InvStd;dX;dScale;dBias;N;C;H;W"},
        {"mcw", "train", "main", "X;Gamma;Beta;Y;RunningMeanIn;RunningVarIn;RunningMeanOut;RunningVarOut;SavedMean;SavedInvStd;N;C;H;W;eps;momentum"},
        {"nhwc", "bwd", "apply", "X;dY;Scale;Mean;InvStd;Workspace;dX;dScale;dBias;N;C;H;W;RowsPerCta;Splits"},
        {"nhwc", "bwd", "fused", "X;dY;Scale;Mean;InvStd;dX;dScale;dBias;N;C;H;W"},
        {"nhwc", "bwd", "reduce", "X;dY;Mean;InvStd;Workspace;N;C;H;W;RowsPerCta"},
        {"nhwc", "infer", "infer", "X;Gamma;Beta;Y;Mean;VarOrInvVar;N;C;H;W;eps;inv_var;RowsPerCta"},
        {"nhwc", "train", "apply", "X;Workspace;Gamma;Beta;Y;RunningMeanIn;RunningVarIn;RunningMeanOut;RunningVarOut;SavedMean;SavedInvStd;N;C;H;W;eps;momentum;RowsPerCta;Splits"},
        {"nhwc", "train", "fused", "X;Gamma;Beta;Y;RunningMeanIn;RunningVarIn;RunningMeanOut;RunningVarOut;SavedMean;SavedInvStd;N;C;H;W;eps;momentum"},
        {"nhwc", "train", "reduce", "X;Workspace;N;C;H;W;RowsPerCta"},
        {"ro", "bwd", "main", "X;dY;Scale;Mean;InvStd;dX;dScale;dBias;SyncI;SyncF;Err;N;C;H;W;NChunk;HwChunk;SplitHw;SplitN;Grid;Epoch;MaxSpin"},
        {"ro", "train", "main", "X;Gamma;Beta;Y;RunningMeanIn;RunningVarIn;RunningMeanOut;RunningVarOut;SavedMean;SavedInvStd;SyncI;SyncF;Err;N;C;H;W;eps;momentum;NChunk;HwChunk;SplitHw;SplitN;Grid;Epoch;MaxSpin"},
        {"split", "bwd", "apply", "X;dY;Scale;Mean;InvStd;Workspace;dX;dScale;dBias;N;C;H;W;NChunk;HwChunk;SplitHw;SplitN"},
        {"split", "bwd", "reduce", "X;dY;Mean;InvStd;Workspace;N;C;H;W;NChunk;HwChunk;SplitHw;SplitN"},
        {"split", "train", "apply", "X;Workspace;Gamma;Beta;Y;RunningMeanIn;RunningVarIn;RunningMeanOut;RunningVarOut;SavedMean;SavedInvStd;N;C;H;W;eps;momentum;NChunk;HwChunk;SplitHw;SplitN"},
        {"split", "train", "reduce", "X;Workspace;N;C;H;W;NChunk;HwChunk;SplitHw;SplitN"},
    };
    return s_rows;
}

/// One problem; refusal is the contract's reason (empty when the problem is within it);
/// served has one character per catalogInstances() entry of its dtype, in catalog
/// order ('1' served), and digest folds the plan digest of each served one, in that
/// order, with FNV-1a 64 (each as 8 little-endian bytes). scoreDigest folds, the same way, the
/// bit pattern of the static-default-order score of each served instance and best is the
/// catalog index of the highest score (the first of equal ones), -1 when none serves.
struct ServedRow
{
    ProblemValues problem;
    const char* refusal;
    const char* served;
    uint64_t digest;
    uint64_t scoreDigest;
    int64_t best;
};

inline const std::vector<ServedRow>& servedMatrix()
{
    static const std::vector<ServedRow> s_rows{
        {{0, 0, 1, 80, 1, 200, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 11408438040750619284ULL, 13486472656016446658ULL, 4},
        {{0, 0, 1, 80, 1, 200, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 17011036542709826751ULL, 13486472656016446658ULL, 4},
        {{0, 0, 1, 80, 1, 200, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 16332710208254895386ULL, 10037080520732815287ULL, 5},
        {{0, 0, 1, 80, 1, 200, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 5941509937085007256ULL, 10037080520732815287ULL, 5},
        {{0, 0, 1, 80, 1, 400, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 14628009193096932617ULL, 16471845097287921299ULL, 4},
        {{0, 0, 1, 80, 1, 400, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 1123750705363831634ULL, 16471845097287921299ULL, 4},
        {{0, 0, 1, 80, 1, 400, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 11026756700374084447ULL, 4909167936941111865ULL, 5},
        {{0, 0, 1, 80, 1, 400, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 7691508263019054665ULL, 4909167936941111865ULL, 5},
        {{0, 0, 16, 80, 1, 200, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 11824803476766090092ULL, 8724055817545223059ULL, 4},
        {{0, 0, 16, 80, 1, 200, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 4653862176371477563ULL, 8724055817545223059ULL, 4},
        {{0, 0, 16, 80, 1, 200, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 16458471718159354004ULL, 5321103514173916075ULL, 5},
        {{0, 0, 16, 80, 1, 200, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 5918686569576294263ULL, 5321103514173916075ULL, 5},
        {{0, 0, 16, 80, 1, 400, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 1052212945103840802ULL, 11011739796520600082ULL, 4},
        {{0, 0, 16, 80, 1, 400, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 12214908734472413822ULL, 11011739796520600082ULL, 4},
        {{0, 0, 16, 80, 1, 400, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 11947667486585791833ULL, 9893656214151848346ULL, 5},
        {{0, 0, 16, 80, 1, 400, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 4252596557600740686ULL, 9893656214151848346ULL, 5},
        {{0, 0, 2, 3, 1, 1, 0, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 8530149259078035663ULL, 1750968009753672804ULL, 2},
        {{0, 0, 2, 3, 1, 1, 0, 0, 1, 0, 1}, "", "001000000000000000000000000000000000000", 2987567858617463277ULL, 1750968009753672804ULL, 2},
        {{0, 0, 2, 3, 1, 1, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 14317367162357909609ULL, 6260003135031493855ULL, 3},
        {{0, 0, 2, 3, 1, 1, 0, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000", 12763485161648572186ULL, 6260003135031493855ULL, 3},
        {{0, 0, 1, 512, 14, 7, 0, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000", 16943971815690476033ULL, 8428243723311491223ULL, 6},
        {{0, 0, 1, 512, 14, 7, 0, 0, 1, 0, 1}, "", "001000110000000000000000000000000000000", 647408069339103191ULL, 8428243723311491223ULL, 6},
        {{0, 0, 1, 512, 14, 7, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000", 6690559485687805932ULL, 1746737587916272879ULL, 3},
        {{0, 0, 1, 512, 14, 7, 0, 1, 1, 0, 1}, "", "000100001000000000000000000000000000000", 706599617799289900ULL, 1746737587916272879ULL, 3},
        {{0, 0, 1, 1024, 28, 7, 0, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000", 6950351967060621255ULL, 2107686797598420394ULL, 6},
        {{0, 0, 1, 1024, 28, 7, 0, 0, 1, 0, 1}, "", "001000110000000000000000000000000000000", 13682895758600873474ULL, 2107686797598420394ULL, 6},
        {{0, 0, 1, 1024, 28, 7, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000", 14367270778801257896ULL, 797631973130160357ULL, 3},
        {{0, 0, 1, 1024, 28, 7, 0, 1, 1, 0, 1}, "", "000100001000000000000000000000000000000", 2531815846032344861ULL, 797631973130160357ULL, 3},
        {{0, 0, 1, 256, 56, 56, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 11735926302010080182ULL, 10905950629450661200ULL, 4},
        {{0, 0, 1, 256, 56, 56, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 2900637525317904983ULL, 10905950629450661200ULL, 4},
        {{0, 0, 1, 256, 56, 56, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 13109867355800424425ULL, 10517760093682678025ULL, 5},
        {{0, 0, 1, 256, 56, 56, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 12037116055914631644ULL, 10517760093682678025ULL, 5},
        {{0, 0, 1, 128, 128, 128, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 11600016405824574014ULL, 17831153731160208786ULL, 4},
        {{0, 0, 1, 128, 128, 128, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 10580046837517718570ULL, 17831153731160208786ULL, 4},
        {{0, 0, 1, 128, 128, 128, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 14913559674285652268ULL, 13655332624162299938ULL, 5},
        {{0, 0, 1, 128, 128, 128, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 13512503926783509532ULL, 13655332624162299938ULL, 5},
        {{0, 0, 1, 230, 896, 28, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 7632161263937926860ULL, 416367057273437071ULL, 4},
        {{0, 0, 1, 230, 896, 28, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 18209875289184840767ULL, 416367057273437071ULL, 4},
        {{0, 0, 1, 230, 896, 28, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 10514434913306416520ULL, 5982756531499684164ULL, 5},
        {{0, 0, 1, 230, 896, 28, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 2665218560919356749ULL, 5982756531499684164ULL, 5},
        {{0, 0, 1, 64, 512, 512, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 16076092481986137652ULL, 52660540831410420ULL, 4},
        {{0, 0, 1, 64, 512, 512, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 4974513140568823934ULL, 52660540831410420ULL, 4},
        {{0, 0, 1, 64, 512, 512, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 17396058494913567090ULL, 11687389332422100700ULL, 5},
        {{0, 0, 1, 64, 512, 512, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 4539459910094495143ULL, 11687389332422100700ULL, 5},
        {{0, 0, 8, 2048, 128, 128, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 4537192259639416117ULL, 15677590779029335848ULL, 4},
        {{0, 0, 8, 2048, 128, 128, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000", 451449743677476453ULL, 15677590779029335848ULL, 4},
        {{0, 0, 8, 2048, 128, 128, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 15388264009659801542ULL, 14545907462460096688ULL, 5},
        {{0, 0, 8, 2048, 128, 128, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000", 13192666730686291204ULL, 14545907462460096688ULL, 5},
        {{0, 0, 2, 3, 1, 1, 2, 0, 0, 0, 1}, "", "00001100000000000000000", 11746179392547811407ULL, 10919856600925552470ULL, 4},
        {{0, 0, 2, 3, 1, 1, 2, 0, 1, 0, 1}, "", "00001100000000000000000", 1551997122263176084ULL, 10919856600925552470ULL, 4},
        {{0, 0, 1, 2048, 20, 20, 2, 0, 0, 0, 1}, "", "11101100000000000000000", 2832247379749947553ULL, 9304223436797825918ULL, 1},
        {{0, 0, 1, 2048, 20, 20, 2, 0, 1, 0, 1}, "", "11101100000000000000000", 600174081599396901ULL, 9304223436797825918ULL, 1},
        {{0, 0, 8, 512, 20, 20, 2, 0, 0, 0, 1}, "", "11101111000000000000000", 7068539154602840650ULL, 17417523925701526247ULL, 1},
        {{0, 0, 8, 512, 20, 20, 2, 0, 1, 0, 1}, "", "11101111000000000000000", 7299974337882936135ULL, 17417523925701526247ULL, 1},
        {{0, 0, 1, 512, 80, 80, 2, 0, 0, 0, 1}, "", "11101100000000000000000", 7040236156491531230ULL, 4764841725361233786ULL, 1},
        {{0, 0, 1, 512, 80, 80, 2, 0, 1, 0, 1}, "", "11101100000000000000000", 17169362337037768821ULL, 4764841725361233786ULL, 1},
        {{0, 0, 8, 2048, 20, 20, 2, 0, 0, 0, 1}, "", "11101111000000000000000", 11633899746101670257ULL, 16896097667491186801ULL, 2},
        {{0, 0, 8, 2048, 20, 20, 2, 0, 1, 0, 1}, "", "11101111000000000000000", 6941155125709503143ULL, 16896097667491186801ULL, 2},
        {{0, 0, 8, 512, 50, 50, 2, 0, 0, 0, 1}, "", "11101111000000000000000", 14611789787699439191ULL, 8016883325433453476ULL, 2},
        {{0, 0, 8, 512, 50, 50, 2, 0, 1, 0, 1}, "", "11101111000000000000000", 7862508201656592026ULL, 8016883325433453476ULL, 2},
        {{0, 0, 8, 512, 80, 80, 2, 0, 0, 0, 1}, "", "11101111000000000000000", 9189271236403649189ULL, 7608700000866141678ULL, 1},
        {{0, 0, 8, 512, 80, 80, 2, 0, 1, 0, 1}, "", "11101111000000000000000", 12035270455930481104ULL, 7608700000866141678ULL, 1},
        {{0, 0, 8, 64, 400, 400, 2, 0, 0, 0, 1}, "", "11101111000000000000000", 17991029141782239916ULL, 10609376544895800066ULL, 1},
        {{0, 0, 8, 64, 400, 400, 2, 0, 1, 0, 1}, "", "11101111000000000000000", 11358984951182601577ULL, 10609376544895800066ULL, 1},
        {{0, 1, 1, 256, 12, 12, 0, 0, 0, 0, 1}, "", "000000000100000100000100000100000100000", 18369745961587620248ULL, 5842254693101578975ULL, 9},
        {{0, 1, 1, 256, 12, 12, 0, 0, 1, 0, 1}, "", "000000000100000100000100000100000100000", 4280217530289234612ULL, 5842254693101578975ULL, 9},
        {{0, 1, 1, 256, 12, 12, 0, 1, 0, 0, 1}, "", "000000000000100000100000100000100000100", 11162788443999241797ULL, 11245266417567353598ULL, 12},
        {{0, 1, 1, 256, 12, 12, 0, 1, 1, 0, 1}, "", "000000000000100000100000100000100000100", 971741617597853125ULL, 11245266417567353598ULL, 12},
        {{0, 1, 4, 3, 112, 112, 0, 0, 0, 0, 1}, "", "000000000000000110000000000000000000000", 12738722457029351974ULL, 7775956008605532400ULL, 15},
        {{0, 1, 4, 3, 112, 112, 0, 0, 1, 0, 1}, "", "000000000000000110000000000000000000000", 966506948291281002ULL, 7775956008605532400ULL, 15},
        {{0, 1, 4, 3, 112, 112, 0, 1, 0, 0, 1}, "", "000000000000000000110000000000000000000", 8377175383724520046ULL, 9197480754118390575ULL, 18},
        {{0, 1, 4, 3, 112, 112, 0, 1, 1, 0, 1}, "", "000000000000000000110000000000000000000", 16891909366535644004ULL, 9197480754118390575ULL, 18},
        {{0, 1, 1, 512, 24, 24, 0, 0, 0, 0, 1}, "", "000000000100000100000100000100000100000", 15381501487385930397ULL, 5461368674050188163ULL, 21},
        {{0, 1, 1, 512, 24, 24, 0, 0, 1, 0, 1}, "", "000000000100000100000100000100000100000", 3245193449224008594ULL, 5461368674050188163ULL, 21},
        {{0, 1, 1, 512, 24, 24, 0, 1, 0, 0, 1}, "", "000000000000100000100000100000100000100", 9319217124624935040ULL, 3345352166828026134ULL, 24},
        {{0, 1, 1, 512, 24, 24, 0, 1, 1, 0, 1}, "", "000000000000100000100000100000100000100", 16549873304406622248ULL, 3345352166828026134ULL, 24},
        {{0, 1, 1, 192, 60, 60, 0, 0, 0, 0, 1}, "", "000000000100000111000100000100000100000", 4016383167641715714ULL, 2732032639841462311ULL, 21},
        {{0, 1, 1, 192, 60, 60, 0, 0, 1, 0, 1}, "", "000000000100000111000100000100000100000", 1743784907923312276ULL, 2732032639841462311ULL, 21},
        {{0, 1, 1, 192, 60, 60, 0, 1, 0, 0, 1}, "", "000000000000100000111000100000100000100", 11865375529093789754ULL, 10543409080726829369ULL, 24},
        {{0, 1, 1, 192, 60, 60, 0, 1, 1, 0, 1}, "", "000000000000100000111000100000100000100", 18063429968617165338ULL, 10543409080726829369ULL, 24},
        {{0, 1, 64, 256, 15, 15, 0, 0, 0, 0, 1}, "", "000000000111000111000110000111000110000", 5365765105510566490ULL, 7585973456362184128ULL, 21},
        {{0, 1, 64, 256, 15, 15, 0, 0, 1, 0, 1}, "", "000000000111000111000110000111000110000", 767324924085098044ULL, 7585973456362184128ULL, 21},
        {{0, 1, 64, 256, 15, 15, 0, 1, 0, 0, 1}, "", "000000000000111000111000110000111000110", 62213721208158526ULL, 16704405624887387210ULL, 24},
        {{0, 1, 64, 256, 15, 15, 0, 1, 1, 0, 1}, "", "000000000000111000111000110000111000110", 260532629388881336ULL, 16704405624887387210ULL, 24},
        {{0, 1, 64, 64, 60, 60, 0, 0, 0, 0, 1}, "", "000000000000000111000000000111000111000", 9137037112433774714ULL, 15456684235220095455ULL, 34},
        {{0, 1, 64, 64, 60, 60, 0, 0, 1, 0, 1}, "", "000000000000000111000000000111000111000", 8288868153940651918ULL, 15456684235220095455ULL, 34},
        {{0, 1, 64, 64, 60, 60, 0, 1, 0, 0, 1}, "", "000000000000000000111000000000111000111", 11929044029272949488ULL, 3402193325241133032ULL, 37},
        {{0, 1, 64, 64, 60, 60, 0, 1, 1, 0, 1}, "", "000000000000000000111000000000111000111", 11233104937397128033ULL, 3402193325241133032ULL, 37},
        {{0, 1, 64, 256, 48, 48, 0, 0, 0, 0, 1}, "", "000000000111000111000111000111000111000", 17934777320767024014ULL, 2371641555553277371ULL, 21},
        {{0, 1, 64, 256, 48, 48, 0, 0, 1, 0, 1}, "", "000000000111000111000111000111000111000", 13882865721503442636ULL, 2371641555553277371ULL, 21},
        {{0, 1, 64, 256, 48, 48, 0, 1, 0, 0, 1}, "", "000000000000111000111000111000111000111", 1865922353728035262ULL, 9208830601351569504ULL, 24},
        {{0, 1, 64, 256, 48, 48, 0, 1, 1, 0, 1}, "", "000000000000111000111000111000111000111", 11185759877002700300ULL, 9208830601351569504ULL, 24},
        {{0, 1, 64, 192, 120, 120, 0, 0, 0, 0, 1}, "", "000000000111000111000111000111000111000", 17543282968309288191ULL, 1770856736993655531ULL, 21},
        {{0, 1, 64, 192, 120, 120, 0, 0, 1, 0, 1}, "", "000000000111000111000111000111000111000", 15678642273056719074ULL, 1770856736993655531ULL, 21},
        {{0, 1, 64, 192, 120, 120, 0, 1, 0, 0, 1}, "", "000000000000111000111000111000111000111", 4013105725488240171ULL, 7592502184533587701ULL, 24},
        {{0, 1, 64, 192, 120, 120, 0, 1, 1, 0, 1}, "", "000000000000111000111000111000111000111", 11387677732060078824ULL, 7592502184533587701ULL, 24},
        {{0, 1, 1, 256, 12, 12, 2, 0, 0, 0, 1}, "", "00000000100100100100100", 3122564043409007629ULL, 11459013436530575129ULL, 17},
        {{0, 1, 1, 256, 12, 12, 2, 0, 1, 0, 1}, "", "00000000100100100100100", 2515177673206067170ULL, 11459013436530575129ULL, 17},
        {{0, 1, 1, 64, 48, 48, 2, 0, 0, 0, 1}, "", "00000000100111000000100", 8810264105519857048ULL, 3832213836732951871ULL, 8},
        {{0, 1, 1, 64, 48, 48, 2, 0, 1, 0, 1}, "", "00000000100111000000100", 291671014789547103ULL, 3832213836732951871ULL, 8},
        {{0, 1, 128, 33, 7, 7, 2, 0, 0, 0, 1}, "", "00000000000111000000000", 12442718118889076350ULL, 12991420846837692824ULL, 11},
        {{0, 1, 128, 33, 7, 7, 2, 0, 1, 0, 1}, "", "00000000000111000000000", 4350879254290148423ULL, 12991420846837692824ULL, 11},
        {{0, 1, 1, 192, 48, 48, 2, 0, 0, 0, 1}, "", "00000000110111110111100", 8963762196337590095ULL, 15139622581616481707ULL, 17},
        {{0, 1, 1, 192, 48, 48, 2, 0, 1, 0, 1}, "", "00000000110111110111100", 6046779606021456958ULL, 15139622581616481707ULL, 17},
        {{0, 1, 64, 256, 12, 12, 2, 0, 0, 0, 1}, "", "00000000111111111111111", 12155404506036373703ULL, 12920621337830514312ULL, 17},
        {{0, 1, 64, 256, 12, 12, 2, 0, 1, 0, 1}, "", "00000000111111111111111", 5716449731322832719ULL, 12920621337830514312ULL, 17},
        {{0, 1, 64, 256, 24, 24, 2, 0, 0, 0, 1}, "", "00000000111111111111111", 17670134089016570658ULL, 12056174055278217105ULL, 17},
        {{0, 1, 64, 256, 24, 24, 2, 0, 1, 0, 1}, "", "00000000111111111111111", 4161774740678332419ULL, 12056174055278217105ULL, 17},
        {{0, 1, 64, 768, 24, 24, 2, 0, 0, 0, 1}, "", "00000000111111111111111", 8387844669773013203ULL, 6608472773804507379ULL, 17},
        {{0, 1, 64, 768, 24, 24, 2, 0, 1, 0, 1}, "", "00000000111111111111111", 4120927876959533829ULL, 6608472773804507379ULL, 17},
        {{0, 1, 64, 192, 120, 120, 2, 0, 0, 0, 1}, "", "00000000111111111111111", 14331614216618974775ULL, 17129665737937910794ULL, 17},
        {{0, 1, 64, 192, 120, 120, 2, 0, 1, 0, 1}, "", "00000000111111111111111", 1868862692365144404ULL, 17129665737937910794ULL, 17},
        {{0, 1, 64, 17, 1, 3, 1, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 16704913541200891064ULL, 17083132160651510054ULL, 15},
        {{0, 1, 64, 17, 1, 3, 1, 0, 1, 0, 1}, "", "000000000000000100000000000000000000000", 385842423745306875ULL, 17083132160651510054ULL, 15},
        {{0, 1, 64, 17, 1, 3, 1, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 16838904162106828903ULL, 4946340783124006358ULL, 18},
        {{0, 1, 64, 17, 1, 3, 1, 1, 1, 0, 1}, "", "000000000000000000100000000000000000000", 14377876615569682132ULL, 4946340783124006358ULL, 18},
        {{0, 1, 12, 7, 3, 9, 0, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 8933567573225647339ULL, 15348240036064937236ULL, 15},
        {{0, 1, 12, 7, 3, 9, 0, 0, 1, 0, 1}, "", "000000000000000100000000000000000000000", 16906802076808625523ULL, 15348240036064937236ULL, 15},
        {{0, 1, 12, 7, 3, 9, 0, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 6665832191954394692ULL, 7601750412832400846ULL, 18},
        {{0, 1, 12, 7, 3, 9, 0, 1, 1, 0, 1}, "", "000000000000000000100000000000000000000", 2679647423334230645ULL, 7601750412832400846ULL, 18},
        {{0, 0, 31, 255, 1, 7, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 8286799651028571079ULL, 13727700031340762477ULL, 2},
        {{0, 0, 31, 255, 1, 7, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 5305729221592610634ULL, 17078429269163953633ULL, 3},
        {{0, 0, 100, 3, 9, 9, 2, 0, 0, 0, 1}, "", "00011100000000000000000", 8738432930332853638ULL, 18167594114768357878ULL, 3},
        {{0, 1, 33, 17, 33, 5, 2, 0, 0, 0, 1}, "", "00000000000100000000000", 11349524421241159155ULL, 15016175258276651956ULL, 11},
        {{0, 1, 33, 17, 33, 5, 2, 0, 1, 0, 1}, "", "00000000000100000000000", 14763176981151090398ULL, 15016175258276651956ULL, 11},
        {{0, 0, 31, 255, 14, 28, 1, 0, 0, 0, 1}, "", "101010000000000000000000000000000000000", 16152507087678970190ULL, 14014489958379038514ULL, 4},
        {{0, 0, 31, 255, 14, 28, 1, 0, 1, 0, 1}, "", "101010000000000000000000000000000000000", 6392873556813856454ULL, 14014489958379038514ULL, 4},
        {{0, 0, 31, 255, 14, 28, 1, 1, 0, 0, 1}, "", "010101000000000000000000000000000000000", 15338174412011356762ULL, 2008455418638590086ULL, 5},
        {{0, 0, 31, 255, 14, 28, 1, 1, 1, 0, 1}, "", "010101000000000000000000000000000000000", 1967282371228968742ULL, 2008455418638590086ULL, 5},
        {{0, 0, 12, 5, 1, 7, 0, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 1328203946102735861ULL, 12428837072306412505ULL, 2},
        {{0, 0, 12, 5, 1, 7, 0, 0, 1, 0, 1}, "", "001000000000000000000000000000000000000", 16125893349904204381ULL, 12428837072306412505ULL, 2},
        {{0, 0, 12, 5, 1, 7, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 9991565407395521666ULL, 12283950902962424460ULL, 3},
        {{0, 0, 12, 5, 1, 7, 0, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000", 12697386928618590576ULL, 12283950902962424460ULL, 3},
        {{0, 1, 127, 96, 3, 33, 0, 0, 0, 0, 1}, "", "000000000110000111000000000110000100000", 3461704131624231319ULL, 15913728859665845850ULL, 9},
        {{0, 1, 127, 96, 3, 33, 0, 0, 1, 0, 1}, "", "000000000110000111000000000110000100000", 15221401584840833811ULL, 15913728859665845850ULL, 9},
        {{0, 1, 127, 96, 3, 33, 0, 1, 0, 0, 1}, "", "000000000000110000111000000000110000100", 12314440962615515883ULL, 15918821351849263221ULL, 12},
        {{0, 1, 127, 96, 3, 33, 0, 1, 1, 0, 1}, "", "000000000000110000111000000000110000100", 8459200495345902528ULL, 15918821351849263221ULL, 12},
        {{0, 1, 128, 3, 13, 1, 0, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 17004901969040555118ULL, 4575950643310165757ULL, 15},
        {{0, 1, 128, 3, 13, 1, 0, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 105666786243131471ULL, 15353783843007596805ULL, 18},
        {{0, 1, 100, 129, 1, 14, 1, 0, 0, 0, 1}, "", "000000000000000110000000000000000000000", 15302708146418170749ULL, 9449748944526401544ULL, 15},
        {{0, 1, 100, 129, 1, 14, 1, 1, 0, 0, 1}, "", "000000000000000000110000000000000000000", 17664800143189966728ULL, 9430799799008813658ULL, 18},
        {{0, 0, 127, 2047, 14, 56, 2, 0, 0, 0, 1}, "", "11101100000000000000000", 12355641216816769416ULL, 14154281997210213439ULL, 1},
        {{0, 0, 127, 2047, 14, 56, 2, 0, 1, 0, 1}, "", "11101100000000000000000", 12147314606591302358ULL, 14154281997210213439ULL, 1},
        {{0, 0, 12, 5, 1, 3, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 13100192929358050264ULL, 12428837072306412505ULL, 2},
        {{0, 0, 12, 5, 1, 3, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 3362628758462762046ULL, 12283950902962424460ULL, 3},
        {{0, 0, 100, 17, 9, 9, 2, 0, 0, 0, 1}, "", "00011100000000000000000", 1742327834325791325ULL, 6299205979375389852ULL, 3},
        {{0, 0, 100, 17, 9, 9, 2, 0, 1, 0, 1}, "", "00011100000000000000000", 7954546809715459945ULL, 6299205979375389852ULL, 3},
        {{0, 0, 100, 1, 5, 17, 0, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 4256395568998403102ULL, 1304799223912559554ULL, 2},
        {{0, 0, 100, 1, 5, 17, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 16170241473619882869ULL, 7603289870566517853ULL, 3},
        {{0, 0, 100, 129, 1, 14, 1, 0, 0, 0, 1}, "", "001000100000000000000000000000000000000", 2339866995031007584ULL, 7539225770360834598ULL, 2},
        {{0, 0, 100, 129, 1, 14, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 1590327110237972143ULL, 16220162755939061255ULL, 3},
        {{0, 1, 127, 7, 28, 9, 1, 0, 0, 0, 1}, "", "000000000000000110000000000000000000000", 3010585439365544494ULL, 13969405351711553396ULL, 15},
        {{0, 1, 127, 7, 28, 9, 1, 1, 0, 0, 1}, "", "000000000000000000110000000000000000000", 14019738281901259384ULL, 16749902161746045544ULL, 18},
        {{0, 1, 31, 255, 13, 7, 0, 0, 0, 0, 1}, "", "000000000000000111000000000000000000000", 15513038650687350712ULL, 5631551143008571892ULL, 16},
        {{0, 1, 31, 255, 13, 7, 0, 1, 0, 0, 1}, "", "000000000000000000111000000000000000000", 9246660745355802337ULL, 14288346811832125836ULL, 19},
        {{0, 1, 127, 2047, 5, 14, 0, 0, 0, 0, 1}, "", "000000000000000111000000000000000000000", 10897533289762187300ULL, 1707983635964619279ULL, 17},
        {{0, 1, 127, 2047, 5, 14, 0, 1, 0, 0, 1}, "", "000000000000000000111000000000000000000", 10479452670063931153ULL, 12635868634390886326ULL, 20},
        {{0, 1, 3, 5, 28, 3, 0, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 8293605732201618805ULL, 15348240036064937236ULL, 15},
        {{0, 1, 3, 5, 28, 3, 0, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 5442194187146284636ULL, 7601750412832400846ULL, 18},
        {{0, 1, 5, 96, 28, 28, 1, 0, 0, 0, 1}, "", "000000000100000111000000000100000100000", 7639983157249745871ULL, 14352200428475525018ULL, 9},
        {{0, 1, 5, 96, 28, 28, 1, 1, 0, 0, 1}, "", "000000000000100000111000000000100000100", 2561923995409128110ULL, 14993204290864618629ULL, 12},
        {{0, 0, 1, 1, 7, 56, 2, 0, 0, 0, 1}, "", "11101100000000000000000", 11748145143525626851ULL, 12993217368333291719ULL, 1},
        {{0, 0, 127, 96, 28, 7, 0, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000", 3818175969550567044ULL, 11026503254357164921ULL, 6},
        {{0, 0, 127, 96, 28, 7, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000", 2458389068177813229ULL, 14893936022120031147ULL, 3},
        {{0, 0, 2, 1, 9, 33, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 6655550750434154686ULL, 1750968009753672804ULL, 2},
        {{0, 0, 2, 1, 9, 33, 1, 0, 1, 0, 1}, "", "001000000000000000000000000000000000000", 16572546106895143402ULL, 1750968009753672804ULL, 2},
        {{0, 0, 2, 1, 9, 33, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 8159802922653782794ULL, 6260003135031493855ULL, 3},
        {{0, 0, 2, 1, 9, 33, 1, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000", 4627380442949785107ULL, 6260003135031493855ULL, 3},
        {{0, 1, 33, 7, 13, 7, 2, 0, 0, 0, 1}, "", "00000000000100000000000", 12851843534061525343ULL, 16745832308969239472ULL, 11},
        {{0, 1, 33, 7, 13, 7, 2, 0, 1, 0, 1}, "", "00000000000100000000000", 4846653088137039150ULL, 16745832308969239472ULL, 11},
        {{0, 1, 2, 31, 5, 56, 2, 0, 0, 0, 1}, "", "00000000000100000000000", 15765439811680392169ULL, 14917964692075897959ULL, 11},
        {{0, 1, 2, 3, 7, 7, 2, 0, 0, 0, 1}, "", "00000000000100000000000", 14690672031140159355ULL, 4205179866175921388ULL, 11},
        {{0, 1, 2, 3, 7, 7, 2, 0, 1, 0, 1}, "", "00000000000100000000000", 822994426825918048ULL, 4205179866175921388ULL, 11},
        {{0, 1, 12, 1, 1, 1, 1, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 2097922191420597619ULL, 1917529106721040896ULL, 15},
        {{0, 1, 12, 1, 1, 1, 1, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 9422431388496300920ULL, 15655555657456246818ULL, 18},
        {{0, 1, 127, 1, 14, 17, 1, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 14498114368070229184ULL, 15574591450360689369ULL, 15},
        {{0, 1, 127, 1, 14, 17, 1, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 6128792533045400184ULL, 7634295659456210903ULL, 18},
        {{0, 0, 64, 3, 1, 1, 2, 0, 0, 0, 1}, "", "00001110000000000000000", 6131058436646906894ULL, 14031897398399904306ULL, 6},
        {{0, 1, 12, 1, 5, 7, 1, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 16456444159852666000ULL, 1917529106721040896ULL, 15},
        {{0, 1, 12, 1, 5, 7, 1, 0, 1, 0, 1}, "", "000000000000000100000000000000000000000", 13235470255233034764ULL, 1917529106721040896ULL, 15},
        {{0, 1, 12, 1, 5, 7, 1, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 10972168345622862034ULL, 15655555657456246818ULL, 18},
        {{0, 1, 12, 1, 5, 7, 1, 1, 1, 0, 1}, "", "000000000000000000100000000000000000000", 5741136658296222953ULL, 15655555657456246818ULL, 18},
        {{0, 0, 127, 7, 13, 33, 2, 0, 0, 0, 1}, "", "00001100000000000000000", 14067152977378584857ULL, 18056016518033216402ULL, 5},
        {{0, 0, 128, 2047, 7, 9, 1, 0, 0, 0, 1}, "", "001000100000000000000000000000000000000", 7277182800783232154ULL, 9582507959287333913ULL, 6},
        {{0, 0, 128, 2047, 7, 9, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 8259266785724122624ULL, 2591546641286464052ULL, 3},
        {{0, 0, 5, 2, 33, 56, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000", 17527559224053816772ULL, 5130909736192396320ULL, 4},
        {{0, 0, 5, 2, 33, 56, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000", 13715117442110346178ULL, 17924543948721831475ULL, 5},
        {{0, 0, 128, 1, 5, 7, 0, 0, 0, 0, 1}, "", "001000100000000000000000000000000000000", 6666000059268536355ULL, 4321922813488396522ULL, 6},
        {{0, 0, 128, 1, 5, 7, 0, 0, 1, 0, 1}, "", "001000100000000000000000000000000000000", 16454026766146417817ULL, 4321922813488396522ULL, 6},
        {{0, 0, 128, 1, 5, 7, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 11748448838723706610ULL, 2819186222567603937ULL, 3},
        {{0, 0, 128, 1, 5, 7, 0, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000", 12262828489311664539ULL, 2819186222567603937ULL, 3},
        {{0, 1, 128, 1, 5, 3, 1, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 8025788308254019866ULL, 3927020025179481224ULL, 15},
        {{0, 1, 128, 1, 5, 3, 1, 0, 1, 0, 1}, "", "000000000000000100000000000000000000000", 13066494917955399248ULL, 3927020025179481224ULL, 15},
        {{0, 1, 128, 1, 5, 3, 1, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 13149971425112383774ULL, 11435277834856513721ULL, 18},
        {{0, 1, 128, 1, 5, 3, 1, 1, 1, 0, 1}, "", "000000000000000000100000000000000000000", 6654683183670252463ULL, 11435277834856513721ULL, 18},
        {{0, 0, 12, 3, 9, 33, 2, 0, 0, 0, 1}, "", "00011100000000000000000", 17909470989055716638ULL, 11574284633883974469ULL, 3},
        {{0, 1, 128, 255, 33, 7, 1, 0, 0, 0, 1}, "", "000000000000000111000000000000000000000", 10176381250242056176ULL, 10333341974311532544ULL, 17},
        {{0, 1, 128, 255, 33, 7, 1, 0, 1, 0, 1}, "", "000000000000000111000000000000000000000", 16786705170077681647ULL, 10333341974311532544ULL, 17},
        {{0, 1, 128, 255, 33, 7, 1, 1, 0, 0, 1}, "", "000000000000000000111000000000000000000", 16515023723547212423ULL, 11612103394798929744ULL, 20},
        {{0, 1, 128, 255, 33, 7, 1, 1, 1, 0, 1}, "", "000000000000000000111000000000000000000", 6189244967908913206ULL, 11612103394798929744ULL, 20},
        {{0, 0, 7, 255, 33, 9, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000", 16382227677040404285ULL, 11983977230814178122ULL, 2},
        {{0, 0, 7, 255, 33, 9, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000", 10370790059808032476ULL, 4150775528624839956ULL, 3},
        {{0, 0, 64, 1000, 33, 3, 1, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000", 16388413136674338275ULL, 13860935753777883616ULL, 6},
        {{0, 0, 64, 1000, 33, 3, 1, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000", 12880523486847112039ULL, 4104340233401166503ULL, 3},
        {{0, 1, 12, 2047, 9, 9, 0, 0, 0, 0, 1}, "", "000000000000000100000000000000000000000", 10710817746292425992ULL, 6148004032434104540ULL, 15},
        {{0, 1, 12, 2047, 9, 9, 0, 0, 1, 0, 1}, "", "000000000000000100000000000000000000000", 5741988987712109752ULL, 6148004032434104540ULL, 15},
        {{0, 1, 12, 2047, 9, 9, 0, 1, 0, 0, 1}, "", "000000000000000000100000000000000000000", 10827315408965167757ULL, 2871498391937003580ULL, 18},
        {{0, 1, 12, 2047, 9, 9, 0, 1, 1, 0, 1}, "", "000000000000000000100000000000000000000", 11965218208177541104ULL, 2871498391937003580ULL, 18},
        {{0, 0, 1, 64, 1, 1, 0, 0, 0, 0, 1}, "", "001000010000000000000000000000000000000", 18233197969223602222ULL, 6404806109753662175ULL, 2},
        {{0, 0, 1, 64, 1, 1, 0, 0, 1, 0, 1}, "", "001000010000000000000000000000000000000", 2274610995293614745ULL, 6404806109753662175ULL, 2},
        {{0, 0, 1, 64, 1, 1, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000", 7664410972332338660ULL, 14074233732392678300ULL, 3},
        {{0, 0, 1, 64, 1, 1, 0, 1, 1, 0, 1}, "", "000100001000000000000000000000000000000", 13372106072562657970ULL, 14074233732392678300ULL, 3},
        {{0, 1, 1, 3, 1, 1, 2, 0, 0, 0, 1}, "", "00000000000100000000000", 5526337493907370269ULL, 4205179866175921388ULL, 11},
        {{0, 1, 1, 3, 1, 1, 2, 0, 1, 0, 1}, "", "00000000000100000000000", 7165520320024947346ULL, 4205179866175921388ULL, 11},
        {{0, 0, 8192, 1024, 32, 32, 0, 0, 0, 0, 1}, "n*c*h*w must be below 2**31 (flat i32 element indexes)", "000000000000000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 1, 8192, 1024, 32, 32, 2, 0, 0, 0, 1}, "n*c*h*w must be below 2**31 (flat i32 element indexes)", "00000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 0, 8, 64, 14, 14, 2, 1, 0, 0, 1}, "out_dtype fp32 is the upcast of a 16-bit X", "00000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 0, 8, 0, 14, 14, 0, 0, 0, 0, 1}, "c must be positive", "000000000000000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
    };
    return s_rows;
}

/// A plan in full (BatchnormAotPlan.serialize): servedMatrix()[row] with the instance-th
/// catalog instance of the row's dtype.
struct FullPlan
{
    size_t row;
    size_t instance;
    std::vector<int64_t> serialized;
};

inline const std::vector<FullPlan>& fullPlans()
{
    static const std::vector<FullPlan> s_plans{
        {0, 7, {0LL, 0LL, 0LL, 0LL, 1LL, -3132065895016540406LL, 40LL, 1LL, 1LL, 512LL, 12LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 1LL, -5808519489758550446LL, 3LL, 80LL, -5808511793177152969LL, 3LL, 1LL, -5808506295619011914LL, 3LL, 200LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL}},
        {0, 0, {0LL, 0LL, 0LL, 0LL, 1LL, 5147429346925276826LL, 1LL, 1LL, 1LL, 1024LL, 12LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 1LL, -5808519489758550446LL, 3LL, 80LL, -5808511793177152969LL, 3LL, 1LL, -5808506295619011914LL, 3LL, 200LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL}},
        {64, 9, {0LL, 0LL, 0LL, 0LL, 1LL, -3825213583372896630LL, 3LL, 2LL, 1LL, 256LL, 13LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 1LL, -5808519489758550446LL, 3LL, 256LL, -5808511793177152969LL, 3LL, 12LL, -5808506295619011914LL, 3LL, 12LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL, 3454632406887709059LL, 3LL, 64LL}},
        {68, 16, {0LL, 0LL, 0LL, 0LL, 1LL, -3479784921401075049LL, 25LL, 3LL, 1LL, 256LL, 13LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 4LL, -5808519489758550446LL, 3LL, 3LL, -5808511793177152969LL, 3LL, 112LL, -5808506295619011914LL, 3LL, 112LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL, 3454632406887709059LL, 3LL, 2048LL}},
    };
    return s_plans;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_infer_test_vectors
