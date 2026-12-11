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
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b1024_v8_u4_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=7df0c0eb06339c3717f14acdcd02b983419d0b76;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b1024_v8_u4_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=cff30e1aeac65d9c3bceadd46a4c1ebe3ab9308b;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v1_u4_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=363a1f5bfc29e51bf0b2421ea2d328f7a6e6f59b;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v1_u4_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=ed7ec09e864b06f74b4a914e8dd7588732d225eb;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v8_u2_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=5b97956e9e500e124cdf13a2a2340ed5c3b565dd;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v8_u2_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=8b2ec38dddcdcda3e531aabecc1d487124f29260;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b256_v8_u2_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=32ee4567af5a83d5faa028b8b4eba406c53ee9ac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_fwd_f16_b512_v8_cpb2_dyn", "dtype=fp16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=e6189f1685ef452685207bdde830867f21edd242;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_fwd_f16_b512_v8_cpb2_dyn_of32", "dtype=fp16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=7f8206bc2ad55220591407306f7d566343979f70;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=87a8621f53a35b414955e251688d792c715de7a1;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=33d70e32d5b814bab7376cd058568caf539755a5;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=9d50c8d7330828039f111ca255318ecb5644de43;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=a93a2c035aab707d33742c837b6b9c7d70d29c0a;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=fd3314297a8f88813f899896a929a23f2615862e;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=a26a5103980fff86d27d32a965e04a1b80191079;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=aae8ae6d8d6921707765e8bb7326bbd6784a6ee0;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=f6e299eb4cc8ada42693c107bd124263215a0fff;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=37f71c560f1fd8baff180e78e75e3223d7f507b5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=01b29a897c02c3d1ae8f0e6160b73cc50ccd96e1;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=67febc943a2226575a3c6c3e3753c6683d2fd6e8;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=685fb413d2d5ac9eb92c033d272b230acd2e6d8e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=09977e906d9f2f37c57bc90da5624b079a07ca31;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=199e1a1ad135778a111995856689708dec051637;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b84538b8458626449e06fac9a1340a4d8e824647;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=cae3667ff2c793116e6b76028b2873d592ffcdc4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=b61b7fe75633278ccfd008fab75b7ca76314f000;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=9fbab030e37dc923a5f1ab03a81ddef67c12b508;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=5a975c6fa23c9390b90cea1c640e0be78740ff9c;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b246e34f1464f2e4b54b77524b1c65d3a9682135;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e88e60f2e3a3e2ba23979d24535786aacbd9b42b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=abf73a2f62bc9734cb66eb22f72b9b0046bbed78;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=237f7a40970514ca02a55719a406a447f4feb1e7;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=7e3c440b035b61e4b47215090e492dc70abd01ab;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=25c23797966d304fe9fe4ef81c075996b1350cb9;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=08e1503be620544d7f30391a3c54e858b62d8ac6;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a3fc8008923c715ccb21c1b577c408fe62cf7d80;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=2ca439e23044f6058b3900d4fbcb13f182456b8e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=07d2a830b95e518defd22e6d8e61875b3f9d38c9;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=f3402e423c1467c0df71b4a9b0648d2a70602cac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx64_v1_u2", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=94ee660004641824a934630625fa2d25ea12748f;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx64_v1_u2", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=55b21a156cda59d111023a959c105d88a550c5dd;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx64_v1_u2", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=ecd801a2b611affd18b079e09d5d6fb4a38f12f4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx64_v1_u2_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=ecaee0717f92140e9810fc6622c631f65dfeae95;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx64_v1_u2_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=d2a119264666e6e75473c53d50e161fb057bfe3b;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx64_v1_u2_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=8bef3e61ce0d93dcee1da69a4d07a7496222e3ee;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=ed6f21163177e1dae6724a769530bea86270e061;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e8996908f516603d9bb34891ad79fe7814059272;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=c135261fefe314937263d411b5852294258b02da;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=844f4dc49170b3878991ac4973a862226b8437ae;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=c9ac6547f211c2517b79c7cc4c0be41ad32744ed;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=6570042629a06df0b40d966f42901cd001b28385;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b1024_v8_u4_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=db50ff5220463ac862bd62b373d111f37fcd9f6c;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b1024_v8_u4_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=a573d63d1fb35f60a3e6a4d63788c74a9d9f3c9d;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v1_u4_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=1b509bbb92cb926c9d3b43bfa7bd4f6edb6cf508;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v1_u4_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=4df58fae73b56a6d3460d5f5116d41a53a0d3cf6;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v8_u2_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=f936163cf6c3d6dc0e149c6efdbdf719360334f3;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v8_u2_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=deb9a42938f0694f73ca1fc43e6f5e350b4683ad;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b256_v8_u2_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=44dfcc134af4598d8cfca70e849909af08cba62a;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_fwd_bf16_b512_v8_cpb2_dyn", "dtype=bf16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=bf5ee71217e84ddda7070b61e6d1f2556e22aa0b;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_fwd_bf16_b512_v8_cpb2_dyn_of32", "dtype=bf16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=092ff38327ba7e42f68421fc98e07e6742be7c1e;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7021a73f06397e528b3623ce184b661beb226cd8;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b91e0ae91d304efb043ba7166f741f55cd8f025f;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a4929dc7f6e3c3f7694e604fd54542b3915b2b6a;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=2793de29ce6d56b1a87f7d57d6886e1f3f35fcbd;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=a72cfcf64bb33e35cbdbc8123d3549eac014bff4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=f71e155fe0a55bfc1b7c6d579f6113fb0ad109ba;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=9cebebdee82e723101403b6d00868101cc886cf2;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=23356466d56ba353015f0a373c85b51617cf243b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=3c3d4d639866cbd36de30f36eb97a194e8d25805;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1ababaa864535f722b39b25ee168af0e0485e178;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=960e286543839ca23548cd418525e5c923971fe6;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1d90797d21761819a7c9bca3b12248f024d3eb53;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=f2f6de8c426239397dd2f4edde1f439cddd517d4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=d089324f1413be0c91e733efb0e73803322411e5;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=d989628165d7398a4fda3ee6ba5f02b509f456f2;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=315759389c71f5a2c9fa72e0965d9516284b986f;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=fd9fd031f5b4bb48175bbe31e56a5bd7a25ea40b;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=5d903bb748820f018f7b50d2407a5e1cdcf6ceab;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=81fda0251ac2f8cb38a0d1d16460a8568382df1b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e74f70a268fcbd1455443796904dc15e6c1913b5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b5cbc6778594f4480a8cf7b6a4acb349b7ee07a3;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1338cb315a38c1e3544d5d9edd6cb704d872bcac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=d531a797b67f1624cb85700f089d38ae4233fae2;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=6f08dee4102891df170f21cfe949491d56ca2b4b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a4396f7164c0c5c81db7737a33d7a14597c3cb78;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7fc7012661ccfb64ba19377272d262f99ccfc29e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=61e65d4c37162f48af65772d2c1f0ec265401094;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=ef2747cd56e0e92acaa9d7028967da694b6711ce;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=0b2b4ee5904026a93a1e88801af61224e81d5cd5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=4e1b40736fa9a4c530042df1d22e23d86e7a62db;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx64_v1_u2", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a606d72266b5ab4aa72b9288b80dbcac32182fe0;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx64_v1_u2", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=69e3c39d696903120c467bfb202ff711c3d8c4d8;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx64_v1_u2", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=175a3778c6a370f713927d6aebe0ed63f456881c;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx64_v1_u2_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=26b68b54acfbc041bcda52f92c5c9801932fbbe8;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx64_v1_u2_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=bff71d91f5132967d6502721fa00da3446f22c4d;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx64_v1_u2_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=37f0c94d41737a42d097bb5ddf9ab5422f267f7a;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=bfcdbbab397c4edd0a53c043cab72a2e64b39fc5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=190bbcd14363eab98ea795c0915e56ad429e18a4;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=0fe9f693c504e3c5de10f05a783187c6b2c4e603;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=a73946acd28b5bef2a1ca27bc4c22e6f5ba982f7;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=542aa7e6b5d9c364a1a655e8f57530e3a995542c;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=cdc0d0fdb66b8e03f4f3faeb35b3f8aa95d85284;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b128_v2_u4_al_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=af02f8f8f9d553b2b3690315af13bd19f7399366;block_size=128;vec=2;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b128_v4_u2_al_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=b6a18b76b53c9bdc74d6b25af26cf56fd2f00e93;block_size=128;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b256_v4_u2_al_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=62352a7c66cd67d2bed7630818bfdfdd009715c1;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_flat_infer_f32_b512_v4_u1_dyn", "dtype=fp32;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=aadc37f980aa7ca6dc132ed152c9569efc44d5b5;block_size=512;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=1;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_b1024_v2_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=fd61931ac5e6bcedf5628fa6ba5f5d7954406e4a;block_size=1024;vec=2;channels_per_block=1;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_b1024_v4_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=477345f1b122847c0365fbf3afcc7eba9c6350a8;block_size=1024;vec=4;channels_per_block=1;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_b1024_v4_ng8_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=d4719c91ef0385cc29d0b7f32fc8210503628621;block_size=1024;vec=4;channels_per_block=1;n_groups=8;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_b512_v2_cpb2_ng8_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=e5a7e0d1b80c52a33c28699c6a5a3b6d3595df15;block_size=512;vec=2;channels_per_block=2;n_groups=8;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=8e02293baf4dfd0afecc245cd9c91ae8ace61f87;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=6c7917a857e9328980c137f3feadf80f4688d5b5;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=8c73b7f5f14abeac958d148b04ddbf7e5e1868c4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=97c20204fad0f061dfa310764ef984c99ec32d4d;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=9622d2407ab4c4c39ae5ad7b60ac268085cf172c;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=299cdb6584712abf803f8e84266df68ed0ccb32e;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=806a4a291e3487de7b62897f831754d2739c14f9;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=0f552b9b2dd06ec7a640d33b6617ab0ac4f77243;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b057486b2243166fbb3854a7eb5c17437d33df66;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7297231a0dd357fde0b218bef51fb3a0be9c0d63;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=57819223aefe702b868ee396e0b847687a235aaf;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=98e542f4ba616995d5ce0d32cbc92b492e101940;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v1_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=b5b9281e16976357ef1d0bc93627aea0f99639fb;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v1_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=c3d84e76c2ff0d079aa795b6de06a6cf12514182;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v1_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=8474a73054a44dd7249ada622270fd86fae7a812;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e598ec6fc6b28802acf98baac214cd0d755f148b;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7203f64734f13d887bcc4251d825e1a554e93bf0;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=1c7f5a711852164f07a68962400db726c828e81d;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=68d31bc5e75722abb28cd958b779fc3ef2552c96;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=0;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=785902a598a1650aab732f06ca9a3440fc22a219;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=1;reg_chunks=0;recompute_stats=0;ragged=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=276e57c4fb50c80817965333566e38c1d8d62175;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0;geom_rank=2;reg_chunks=0;recompute_stats=0;ragged=0"},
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
        {{0, 0, 1, 80, 1, 200, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 16150679889246545895ULL, 6875694749674285576ULL, 4},
        {{0, 0, 1, 80, 1, 200, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 8897919243781910283ULL, 6875694749674285576ULL, 4},
        {{0, 0, 1, 80, 1, 200, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 18433103686049743849ULL, 11909061909754857492ULL, 5},
        {{0, 0, 1, 80, 1, 200, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 17858228306715940537ULL, 11909061909754857492ULL, 5},
        {{0, 0, 1, 80, 1, 400, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 3256755965157550803ULL, 4862591864011075281ULL, 4},
        {{0, 0, 1, 80, 1, 400, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 7039323653546065601ULL, 4862591864011075281ULL, 4},
        {{0, 0, 1, 80, 1, 400, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 5918572118581517257ULL, 9912169298275667943ULL, 5},
        {{0, 0, 1, 80, 1, 400, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 3207064835384852959ULL, 9912169298275667943ULL, 5},
        {{0, 0, 16, 80, 1, 200, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 18055796536146745008ULL, 15641856084700868168ULL, 4},
        {{0, 0, 16, 80, 1, 200, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 5055667362414994800ULL, 15641856084700868168ULL, 4},
        {{0, 0, 16, 80, 1, 200, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 3993212377989223613ULL, 15727334263457570765ULL, 5},
        {{0, 0, 16, 80, 1, 200, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 11498121523457981803ULL, 15727334263457570765ULL, 5},
        {{0, 0, 16, 80, 1, 400, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 1195491926522291642ULL, 17221000840749527197ULL, 4},
        {{0, 0, 16, 80, 1, 400, 1, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 16512952034954057283ULL, 17221000840749527197ULL, 4},
        {{0, 0, 16, 80, 1, 400, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 2405034044866129404ULL, 17563513800840896322ULL, 5},
        {{0, 0, 16, 80, 1, 400, 1, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 14528253243733990651ULL, 17563513800840896322ULL, 5},
        {{0, 0, 2, 3, 1, 1, 0, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 8530149259078035663ULL, 16394424883239836903ULL, 2},
        {{0, 0, 2, 3, 1, 1, 0, 0, 1, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 2987567858617463277ULL, 16394424883239836903ULL, 2},
        {{0, 0, 2, 3, 1, 1, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 14317367162357909609ULL, 7748172440507202908ULL, 3},
        {{0, 0, 2, 3, 1, 1, 0, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 12763485161648572186ULL, 7748172440507202908ULL, 3},
        {{0, 0, 1, 512, 14, 7, 0, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000000000000000", 3967714246962451345ULL, 14017794759646597338ULL, 6},
        {{0, 0, 1, 512, 14, 7, 0, 0, 1, 0, 1}, "", "001000110000000000000000000000000000000000000000000", 5801926033399435717ULL, 14017794759646597338ULL, 6},
        {{0, 0, 1, 512, 14, 7, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 4901846824318295355ULL, 13828464759130612164ULL, 3},
        {{0, 0, 1, 512, 14, 7, 0, 1, 1, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 10905880953299947964ULL, 13828464759130612164ULL, 3},
        {{0, 0, 1, 1024, 28, 7, 0, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000000000000000", 18331195934907396910ULL, 15930443731214321727ULL, 6},
        {{0, 0, 1, 1024, 28, 7, 0, 0, 1, 0, 1}, "", "001000110000000000000000000000000000000000000000000", 2960877362939867019ULL, 15930443731214321727ULL, 6},
        {{0, 0, 1, 1024, 28, 7, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 3645011332415261272ULL, 8858200078602964974ULL, 3},
        {{0, 0, 1, 1024, 28, 7, 0, 1, 1, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 2366008639233261573ULL, 8858200078602964974ULL, 3},
        {{0, 0, 1, 256, 56, 56, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 5577645787991513218ULL, 6784761230255944194ULL, 4},
        {{0, 0, 1, 256, 56, 56, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 14486703981840314383ULL, 6784761230255944194ULL, 4},
        {{0, 0, 1, 256, 56, 56, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 17660507574770169452ULL, 7301299964649632252ULL, 5},
        {{0, 0, 1, 256, 56, 56, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 10351229660185525455ULL, 7301299964649632252ULL, 5},
        {{0, 0, 1, 128, 128, 128, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 6179661655842566720ULL, 5434323843319599406ULL, 4},
        {{0, 0, 1, 128, 128, 128, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 14238420073775163002ULL, 5434323843319599406ULL, 4},
        {{0, 0, 1, 128, 128, 128, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 15482050584124999488ULL, 3708317093816543610ULL, 5},
        {{0, 0, 1, 128, 128, 128, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 8203528004675224591ULL, 3708317093816543610ULL, 5},
        {{0, 0, 1, 230, 896, 28, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 4813469263451949446ULL, 11771109521966737615ULL, 4},
        {{0, 0, 1, 230, 896, 28, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 2527017553616371023ULL, 11771109521966737615ULL, 4},
        {{0, 0, 1, 230, 896, 28, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 287553019746209145ULL, 15257857553363419573ULL, 5},
        {{0, 0, 1, 230, 896, 28, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 7973507580041384861ULL, 15257857553363419573ULL, 5},
        {{0, 0, 1, 64, 512, 512, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 15043356050488175322ULL, 4130619883437141014ULL, 4},
        {{0, 0, 1, 64, 512, 512, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 1069455049034630444ULL, 4130619883437141014ULL, 4},
        {{0, 0, 1, 64, 512, 512, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 519540811366556613ULL, 7857303674626265254ULL, 5},
        {{0, 0, 1, 64, 512, 512, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 2864565498801868638ULL, 7857303674626265254ULL, 5},
        {{0, 0, 8, 2048, 128, 128, 0, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 8729253267319469886ULL, 1603456949850801920ULL, 4},
        {{0, 0, 8, 2048, 128, 128, 0, 0, 1, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 6315211902382348265ULL, 1603456949850801920ULL, 4},
        {{0, 0, 8, 2048, 128, 128, 0, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 4209245540863342807ULL, 15988962169585808385ULL, 5},
        {{0, 0, 8, 2048, 128, 128, 0, 1, 1, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 3437163627702079050ULL, 15988962169585808385ULL, 5},
        {{0, 0, 2, 3, 1, 1, 2, 0, 0, 0, 1}, "", "00001100000000000000000000000", 16562997938625557021ULL, 14735994131394186008ULL, 4},
        {{0, 0, 2, 3, 1, 1, 2, 0, 1, 0, 1}, "", "00001100000000000000000000000", 3071294139002910905ULL, 14735994131394186008ULL, 4},
        {{0, 0, 1, 2048, 20, 20, 2, 0, 0, 0, 1}, "", "11101100000000000000000000000", 4941810953785747948ULL, 12567171230768110095ULL, 1},
        {{0, 0, 1, 2048, 20, 20, 2, 0, 1, 0, 1}, "", "11101100000000000000000000000", 4574211166616534845ULL, 12567171230768110095ULL, 1},
        {{0, 0, 8, 512, 20, 20, 2, 0, 0, 0, 1}, "", "11101111000000000000000000000", 17038561264307771638ULL, 10365442760771708314ULL, 1},
        {{0, 0, 8, 512, 20, 20, 2, 0, 1, 0, 1}, "", "11101111000000000000000000000", 17386543239583910957ULL, 10365442760771708314ULL, 1},
        {{0, 0, 1, 512, 80, 80, 2, 0, 0, 0, 1}, "", "11101100000000000000000000000", 3459355907551730491ULL, 17251965729904092983ULL, 1},
        {{0, 0, 1, 512, 80, 80, 2, 0, 1, 0, 1}, "", "11101100000000000000000000000", 10404407408963835936ULL, 17251965729904092983ULL, 1},
        {{0, 0, 8, 2048, 20, 20, 2, 0, 0, 0, 1}, "", "11101111000000000000000000000", 15553079127367728226ULL, 14673184384516011754ULL, 2},
        {{0, 0, 8, 2048, 20, 20, 2, 0, 1, 0, 1}, "", "11101111000000000000000000000", 12047165368578701017ULL, 14673184384516011754ULL, 2},
        {{0, 0, 8, 512, 50, 50, 2, 0, 0, 0, 1}, "", "11101111000000000000000000000", 7213109597583774415ULL, 7305009576246038847ULL, 2},
        {{0, 0, 8, 512, 50, 50, 2, 0, 1, 0, 1}, "", "11101111000000000000000000000", 1296950011565123937ULL, 7305009576246038847ULL, 2},
        {{0, 0, 8, 512, 80, 80, 2, 0, 0, 0, 1}, "", "11101111000000000000000000000", 14080522363136221775ULL, 1753732818181695835ULL, 1},
        {{0, 0, 8, 512, 80, 80, 2, 0, 1, 0, 1}, "", "11101111000000000000000000000", 2411494967486873051ULL, 1753732818181695835ULL, 1},
        {{0, 0, 8, 64, 400, 400, 2, 0, 0, 0, 1}, "", "11101111000000000000000000000", 8093693933811876929ULL, 12208988023190706505ULL, 1},
        {{0, 0, 8, 64, 400, 400, 2, 0, 1, 0, 1}, "", "11101111000000000000000000000", 3167948064647042176ULL, 12208988023190706505ULL, 1},
        {{0, 1, 1, 256, 12, 12, 0, 0, 0, 0, 1}, "", "000000000100000100000100000100000100000100000100000", 11285712700308263137ULL, 427321137959237536ULL, 15},
        {{0, 1, 1, 256, 12, 12, 0, 0, 1, 0, 1}, "", "000000000100000100000100000100000100000100000100000", 13798202887587409459ULL, 427321137959237536ULL, 15},
        {{0, 1, 1, 256, 12, 12, 0, 1, 0, 0, 1}, "", "000000000000100000100000100000100000100000100000100", 9782276045751555464ULL, 5889321851717275854ULL, 18},
        {{0, 1, 1, 256, 12, 12, 0, 1, 1, 0, 1}, "", "000000000000100000100000100000100000100000100000100", 4243180339475417426ULL, 5889321851717275854ULL, 18},
        {{0, 1, 4, 3, 112, 112, 0, 0, 0, 0, 1}, "", "000000000000000000000110000000000000000000000000000", 12738722457029351974ULL, 13188755714318309581ULL, 21},
        {{0, 1, 4, 3, 112, 112, 0, 0, 1, 0, 1}, "", "000000000000000000000110000000000000000000000000000", 966506948291281002ULL, 13188755714318309581ULL, 21},
        {{0, 1, 4, 3, 112, 112, 0, 1, 0, 0, 1}, "", "000000000000000000000000110000000000000000000000000", 8377175383724520046ULL, 14679149827592588490ULL, 24},
        {{0, 1, 4, 3, 112, 112, 0, 1, 1, 0, 1}, "", "000000000000000000000000110000000000000000000000000", 16891909366535644004ULL, 14679149827592588490ULL, 24},
        {{0, 1, 1, 512, 24, 24, 0, 0, 0, 0, 1}, "", "000000000111000100000100000100000100000111000100000", 2045724938471179179ULL, 15696283035527428945ULL, 39},
        {{0, 1, 1, 512, 24, 24, 0, 0, 1, 0, 1}, "", "000000000111000100000100000100000100000111000100000", 3113350218404747048ULL, 15696283035527428945ULL, 39},
        {{0, 1, 1, 512, 24, 24, 0, 1, 0, 0, 1}, "", "000000000000111000100000100000100000100000111000100", 13576326783123328003ULL, 12790161505638225646ULL, 42},
        {{0, 1, 1, 512, 24, 24, 0, 1, 1, 0, 1}, "", "000000000000111000100000100000100000100000111000100", 4573429678751709810ULL, 12790161505638225646ULL, 42},
        {{0, 1, 1, 192, 60, 60, 0, 0, 0, 0, 1}, "", "000000000111000100000111000100000100000111000100000", 2575942135668713122ULL, 1767081304434875148ULL, 27},
        {{0, 1, 1, 192, 60, 60, 0, 0, 1, 0, 1}, "", "000000000111000100000111000100000100000111000100000", 18380686205139349678ULL, 1767081304434875148ULL, 27},
        {{0, 1, 1, 192, 60, 60, 0, 1, 0, 0, 1}, "", "000000000000111000100000111000100000100000111000100", 5877109427783855617ULL, 3959494196371755584ULL, 30},
        {{0, 1, 1, 192, 60, 60, 0, 1, 1, 0, 1}, "", "000000000000111000100000111000100000100000111000100", 5141061699996118975ULL, 3959494196371755584ULL, 30},
        {{0, 1, 64, 256, 15, 15, 0, 0, 0, 0, 1}, "", "000000000111000111000111000110000111000111000110000", 2414945237338188854ULL, 12687412496582351182ULL, 27},
        {{0, 1, 64, 256, 15, 15, 0, 0, 1, 0, 1}, "", "000000000111000111000111000110000111000111000110000", 5685739130029307443ULL, 12687412496582351182ULL, 27},
        {{0, 1, 64, 256, 15, 15, 0, 1, 0, 0, 1}, "", "000000000000111000111000111000110000111000111000110", 46101543264802737ULL, 3790283918725546708ULL, 30},
        {{0, 1, 64, 256, 15, 15, 0, 1, 1, 0, 1}, "", "000000000000111000111000111000110000111000111000110", 6638278611413559148ULL, 3790283918725546708ULL, 30},
        {{0, 1, 64, 64, 60, 60, 0, 0, 0, 0, 1}, "", "000000000111000000000111000000000111000111000111000", 7158446923434210846ULL, 270035770675893738ULL, 46},
        {{0, 1, 64, 64, 60, 60, 0, 0, 1, 0, 1}, "", "000000000111000000000111000000000111000111000111000", 12008864692586702279ULL, 270035770675893738ULL, 46},
        {{0, 1, 64, 64, 60, 60, 0, 1, 0, 0, 1}, "", "000000000000111000000000111000000000111000111000111", 53060158176369007ULL, 5948338117019388231ULL, 49},
        {{0, 1, 64, 64, 60, 60, 0, 1, 1, 0, 1}, "", "000000000000111000000000111000000000111000111000111", 11495216235045142068ULL, 5948338117019388231ULL, 49},
        {{0, 1, 64, 256, 48, 48, 0, 0, 0, 0, 1}, "", "000000000111000111000111000111000111000111000111000", 5354375067523062481ULL, 939367267404664024ULL, 27},
        {{0, 1, 64, 256, 48, 48, 0, 0, 1, 0, 1}, "", "000000000111000111000111000111000111000111000111000", 5750163274521500641ULL, 939367267404664024ULL, 27},
        {{0, 1, 64, 256, 48, 48, 0, 1, 0, 0, 1}, "", "000000000000111000111000111000111000111000111000111", 13180722799540764110ULL, 4272920043660456632ULL, 30},
        {{0, 1, 64, 256, 48, 48, 0, 1, 1, 0, 1}, "", "000000000000111000111000111000111000111000111000111", 13210069942234647372ULL, 4272920043660456632ULL, 30},
        {{0, 1, 64, 192, 120, 120, 0, 0, 0, 0, 1}, "", "000000000111000111000111000111000111000111000111000", 1515900061571798299ULL, 10320890720245545110ULL, 27},
        {{0, 1, 64, 192, 120, 120, 0, 0, 1, 0, 1}, "", "000000000111000111000111000111000111000111000111000", 11832731975877797743ULL, 10320890720245545110ULL, 27},
        {{0, 1, 64, 192, 120, 120, 0, 1, 0, 0, 1}, "", "000000000000111000111000111000111000111000111000111", 189988513233405227ULL, 11769397668709497354ULL, 30},
        {{0, 1, 64, 192, 120, 120, 0, 1, 1, 0, 1}, "", "000000000000111000111000111000111000111000111000111", 8462177156745853814ULL, 11769397668709497354ULL, 30},
        {{0, 1, 1, 256, 12, 12, 2, 0, 0, 0, 1}, "", "00000000100100100100100100100", 18347398410515983099ULL, 15216892875135583091ULL, 23},
        {{0, 1, 1, 256, 12, 12, 2, 0, 1, 0, 1}, "", "00000000100100100100100100100", 7189050543144014793ULL, 15216892875135583091ULL, 23},
        {{0, 1, 1, 64, 48, 48, 2, 0, 0, 0, 1}, "", "00000000110100111000111000100", 12107687345064435042ULL, 88110229675609711ULL, 11},
        {{0, 1, 1, 64, 48, 48, 2, 0, 1, 0, 1}, "", "00000000110100111000111000100", 3990175636745147422ULL, 88110229675609711ULL, 11},
        {{0, 1, 128, 33, 7, 7, 2, 0, 0, 0, 1}, "", "00000000111000111000111000000", 13557508604949863551ULL, 10417229733795830492ULL, 8},
        {{0, 1, 128, 33, 7, 7, 2, 0, 1, 0, 1}, "", "00000000111000111000111000000", 2805627240119101573ULL, 10417229733795830492ULL, 8},
        {{0, 1, 1, 192, 48, 48, 2, 0, 0, 0, 1}, "", "00000000111110111110111111100", 9338776914918571823ULL, 4304727618894988704ULL, 23},
        {{0, 1, 1, 192, 48, 48, 2, 0, 1, 0, 1}, "", "00000000111110111110111111100", 10718380431062015208ULL, 4304727618894988704ULL, 23},
        {{0, 1, 64, 256, 12, 12, 2, 0, 0, 0, 1}, "", "00000000111111111111111111111", 12667718381138896843ULL, 4728056794169630221ULL, 23},
        {{0, 1, 64, 256, 12, 12, 2, 0, 1, 0, 1}, "", "00000000111111111111111111111", 2717116510070004520ULL, 4728056794169630221ULL, 23},
        {{0, 1, 64, 256, 24, 24, 2, 0, 0, 0, 1}, "", "00000000111111111111111111111", 4014443730335284304ULL, 12272960248745256133ULL, 23},
        {{0, 1, 64, 256, 24, 24, 2, 0, 1, 0, 1}, "", "00000000111111111111111111111", 10904529715567922306ULL, 12272960248745256133ULL, 23},
        {{0, 1, 64, 768, 24, 24, 2, 0, 0, 0, 1}, "", "00000000111111111111111111111", 512658494044667302ULL, 4290504673194471157ULL, 23},
        {{0, 1, 64, 768, 24, 24, 2, 0, 1, 0, 1}, "", "00000000111111111111111111111", 11801910770199341880ULL, 4290504673194471157ULL, 23},
        {{0, 1, 64, 192, 120, 120, 2, 0, 0, 0, 1}, "", "00000000111111111111111111111", 1664318177156922441ULL, 17667799832545637637ULL, 23},
        {{0, 1, 64, 192, 120, 120, 2, 0, 1, 0, 1}, "", "00000000111111111111111111111", 15442620217685682689ULL, 17667799832545637637ULL, 23},
        {{0, 1, 64, 17, 1, 3, 1, 0, 0, 0, 1}, "", "000000000100000000000100000000000000000000000000000", 17774410621805910876ULL, 8231884056853986245ULL, 21},
        {{0, 1, 64, 17, 1, 3, 1, 0, 1, 0, 1}, "", "000000000100000000000100000000000000000000000000000", 8464675558399816819ULL, 8231884056853986245ULL, 21},
        {{0, 1, 64, 17, 1, 3, 1, 1, 0, 0, 1}, "", "000000000000100000000000100000000000000000000000000", 6646338170043988979ULL, 17780342609463041087ULL, 24},
        {{0, 1, 64, 17, 1, 3, 1, 1, 1, 0, 1}, "", "000000000000100000000000100000000000000000000000000", 6726296044301584072ULL, 17780342609463041087ULL, 24},
        {{0, 1, 12, 7, 3, 9, 0, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 8933567573225647339ULL, 15659126650720366290ULL, 21},
        {{0, 1, 12, 7, 3, 9, 0, 0, 1, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 16906802076808625523ULL, 15659126650720366290ULL, 21},
        {{0, 1, 12, 7, 3, 9, 0, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 6665832191954394692ULL, 17075803030719073218ULL, 24},
        {{0, 1, 12, 7, 3, 9, 0, 1, 1, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 2679647423334230645ULL, 17075803030719073218ULL, 24},
        {{0, 0, 31, 255, 1, 7, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 8286799651028571079ULL, 7880202797465464528ULL, 2},
        {{0, 0, 31, 255, 1, 7, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 5305729221592610634ULL, 13658702259483443492ULL, 3},
        {{0, 0, 100, 3, 9, 9, 2, 0, 0, 0, 1}, "", "00011100000000000000000000000", 4323850485025641784ULL, 14918475226871815711ULL, 3},
        {{0, 1, 33, 17, 33, 5, 2, 0, 0, 0, 1}, "", "00000000110000100000000000000", 13614358144391730419ULL, 5633788149715204300ULL, 14},
        {{0, 1, 33, 17, 33, 5, 2, 0, 1, 0, 1}, "", "00000000110000100000000000000", 18208016210474042865ULL, 5633788149715204300ULL, 14},
        {{0, 0, 31, 255, 14, 28, 1, 0, 0, 0, 1}, "", "101010000000000000000000000000000000000000000000000", 16152507087678970190ULL, 12817591915669365077ULL, 4},
        {{0, 0, 31, 255, 14, 28, 1, 0, 1, 0, 1}, "", "101010000000000000000000000000000000000000000000000", 6392873556813856454ULL, 12817591915669365077ULL, 4},
        {{0, 0, 31, 255, 14, 28, 1, 1, 0, 0, 1}, "", "010101000000000000000000000000000000000000000000000", 15338174412011356762ULL, 15853534337140751488ULL, 5},
        {{0, 0, 31, 255, 14, 28, 1, 1, 1, 0, 1}, "", "010101000000000000000000000000000000000000000000000", 1967282371228968742ULL, 15853534337140751488ULL, 5},
        {{0, 0, 12, 5, 1, 7, 0, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 1328203946102735861ULL, 135988933795582196ULL, 2},
        {{0, 0, 12, 5, 1, 7, 0, 0, 1, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 16125893349904204381ULL, 135988933795582196ULL, 2},
        {{0, 0, 12, 5, 1, 7, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 9991565407395521666ULL, 3157156079090697221ULL, 3},
        {{0, 0, 12, 5, 1, 7, 0, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 12697386928618590576ULL, 3157156079090697221ULL, 3},
        {{0, 1, 127, 96, 3, 33, 0, 0, 0, 0, 1}, "", "000000000111000110000111000000000110000111000100000", 11818758395286352812ULL, 6329017112530628219ULL, 15},
        {{0, 1, 127, 96, 3, 33, 0, 0, 1, 0, 1}, "", "000000000111000110000111000000000110000111000100000", 16491218309089312367ULL, 6329017112530628219ULL, 15},
        {{0, 1, 127, 96, 3, 33, 0, 1, 0, 0, 1}, "", "000000000000111000110000111000000000110000111000100", 294071899716878987ULL, 15261633347682487245ULL, 18},
        {{0, 1, 127, 96, 3, 33, 0, 1, 1, 0, 1}, "", "000000000000111000110000111000000000110000111000100", 15621302550109910161ULL, 15261633347682487245ULL, 18},
        {{0, 1, 128, 3, 13, 1, 0, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 17004901969040555118ULL, 12631161032184659368ULL, 21},
        {{0, 1, 128, 3, 13, 1, 0, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 105666786243131471ULL, 17442319435291746313ULL, 24},
        {{0, 1, 100, 129, 1, 14, 1, 0, 0, 0, 1}, "", "000000000110000000000110000000000000000111000000000", 16581974049181497758ULL, 576801736978758984ULL, 9},
        {{0, 1, 100, 129, 1, 14, 1, 1, 0, 0, 1}, "", "000000000000110000000000110000000000000000111000000", 18238173848408928288ULL, 16148058953265084815ULL, 12},
        {{0, 0, 127, 2047, 14, 56, 2, 0, 0, 0, 1}, "", "11101100000000000000000000000", 14966359706890436028ULL, 13338736018259467265ULL, 1},
        {{0, 0, 127, 2047, 14, 56, 2, 0, 1, 0, 1}, "", "11101100000000000000000000000", 83781426968296832ULL, 13338736018259467265ULL, 1},
        {{0, 0, 12, 5, 1, 3, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 13100192929358050264ULL, 135988933795582196ULL, 2},
        {{0, 0, 12, 5, 1, 3, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 3362628758462762046ULL, 3157156079090697221ULL, 3},
        {{0, 0, 100, 17, 9, 9, 2, 0, 0, 0, 1}, "", "00011100000000000000000000000", 10545247212112570642ULL, 16970804277561368924ULL, 3},
        {{0, 0, 100, 17, 9, 9, 2, 0, 1, 0, 1}, "", "00011100000000000000000000000", 13434816646698756079ULL, 16970804277561368924ULL, 3},
        {{0, 0, 100, 1, 5, 17, 0, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 4256395568998403102ULL, 3855591104425731389ULL, 2},
        {{0, 0, 100, 1, 5, 17, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 16170241473619882869ULL, 9438640951849919769ULL, 3},
        {{0, 0, 100, 129, 1, 14, 1, 0, 0, 0, 1}, "", "001000100000000000000000000000000000000000000000000", 2339866995031007584ULL, 10579671869492346955ULL, 2},
        {{0, 0, 100, 129, 1, 14, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 1590327110237972143ULL, 16245507101789111933ULL, 3},
        {{0, 1, 127, 7, 28, 9, 1, 0, 0, 0, 1}, "", "000000000000000000000110000000000000000000000000000", 3010585439365544494ULL, 17143943471465530712ULL, 21},
        {{0, 1, 127, 7, 28, 9, 1, 1, 0, 0, 1}, "", "000000000000000000000000110000000000000000000000000", 14019738281901259384ULL, 610757364455605605ULL, 24},
        {{0, 1, 31, 255, 13, 7, 0, 0, 0, 0, 1}, "", "000000000111000000000111000000000000000111000000000", 6883103829452568391ULL, 8760525385688920216ULL, 39},
        {{0, 1, 31, 255, 13, 7, 0, 1, 0, 0, 1}, "", "000000000000111000000000111000000000000000111000000", 9602311659192472835ULL, 16071312891781339238ULL, 42},
        {{0, 1, 127, 2047, 5, 14, 0, 0, 0, 0, 1}, "", "000000000111000000000111000000000000000111000000000", 3045991458042491366ULL, 14014839992523017412ULL, 41},
        {{0, 1, 127, 2047, 5, 14, 0, 1, 0, 0, 1}, "", "000000000000111000000000111000000000000000111000000", 4636611152902019087ULL, 14976535266668264113ULL, 44},
        {{0, 1, 3, 5, 28, 3, 0, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 8293605732201618805ULL, 15659126650720366290ULL, 21},
        {{0, 1, 3, 5, 28, 3, 0, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 5442194187146284636ULL, 17075803030719073218ULL, 24},
        {{0, 1, 5, 96, 28, 28, 1, 0, 0, 0, 1}, "", "000000000111000100000111000000000100000111000100000", 17077572805473751290ULL, 11531265284219659116ULL, 39},
        {{0, 1, 5, 96, 28, 28, 1, 1, 0, 0, 1}, "", "000000000000111000100000111000000000100000111000100", 11703231661115031266ULL, 13334279995803891063ULL, 42},
        {{0, 0, 1, 1, 7, 56, 2, 0, 0, 0, 1}, "", "11101100000000000000000000000", 1176508486494025827ULL, 629462513838342836ULL, 1},
        {{0, 0, 127, 96, 28, 7, 0, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000000000000000", 7498572433548397270ULL, 9260168123359940964ULL, 6},
        {{0, 0, 127, 96, 28, 7, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 9287763040959576865ULL, 6150393459835694525ULL, 3},
        {{0, 0, 2, 1, 9, 33, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 6655550750434154686ULL, 16394424883239836903ULL, 2},
        {{0, 0, 2, 1, 9, 33, 1, 0, 1, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 16572546106895143402ULL, 16394424883239836903ULL, 2},
        {{0, 0, 2, 1, 9, 33, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 8159802922653782794ULL, 7748172440507202908ULL, 3},
        {{0, 0, 2, 1, 9, 33, 1, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 4627380442949785107ULL, 7748172440507202908ULL, 3},
        {{0, 1, 33, 7, 13, 7, 2, 0, 0, 0, 1}, "", "00000000000000100000000000000", 12851843534061525343ULL, 6473770261968372446ULL, 14},
        {{0, 1, 33, 7, 13, 7, 2, 0, 1, 0, 1}, "", "00000000000000100000000000000", 4846653088137039150ULL, 6473770261968372446ULL, 14},
        {{0, 1, 2, 31, 5, 56, 2, 0, 0, 0, 1}, "", "00000000100000100000000000000", 8675061321408736961ULL, 5274022035577761230ULL, 8},
        {{0, 1, 2, 3, 7, 7, 2, 0, 0, 0, 1}, "", "00000000000000100000000000000", 14690672031140159355ULL, 12971971154274421275ULL, 14},
        {{0, 1, 2, 3, 7, 7, 2, 0, 1, 0, 1}, "", "00000000000000100000000000000", 822994426825918048ULL, 12971971154274421275ULL, 14},
        {{0, 1, 12, 1, 1, 1, 1, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 2097922191420597619ULL, 4135946845654324579ULL, 21},
        {{0, 1, 12, 1, 1, 1, 1, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 9422431388496300920ULL, 5652700660290214897ULL, 24},
        {{0, 1, 127, 1, 14, 17, 1, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 14498114368070229184ULL, 11373309402260077869ULL, 21},
        {{0, 1, 127, 1, 14, 17, 1, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 6128792533045400184ULL, 8412840903242124583ULL, 24},
        {{0, 0, 64, 3, 1, 1, 2, 0, 0, 0, 1}, "", "00001110000000000000000000000", 17705971077289548516ULL, 13680977178748420830ULL, 6},
        {{0, 1, 12, 1, 5, 7, 1, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 16456444159852666000ULL, 4135946845654324579ULL, 21},
        {{0, 1, 12, 1, 5, 7, 1, 0, 1, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 13235470255233034764ULL, 4135946845654324579ULL, 21},
        {{0, 1, 12, 1, 5, 7, 1, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 10972168345622862034ULL, 5652700660290214897ULL, 24},
        {{0, 1, 12, 1, 5, 7, 1, 1, 1, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 5741136658296222953ULL, 5652700660290214897ULL, 24},
        {{0, 0, 127, 7, 13, 33, 2, 0, 0, 0, 1}, "", "00001100000000000000000000000", 4759060071462382239ULL, 10265104694500102402ULL, 5},
        {{0, 0, 128, 2047, 7, 9, 1, 0, 0, 0, 1}, "", "001000100000000000000000000000000000000000000000000", 7277182800783232154ULL, 13577438986360014233ULL, 6},
        {{0, 0, 128, 2047, 7, 9, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 8259266785724122624ULL, 17629644765952312738ULL, 3},
        {{0, 0, 5, 2, 33, 56, 1, 0, 0, 0, 1}, "", "101010010000000000000000000000000000000000000000000", 3354186253004219586ULL, 6666676323916647641ULL, 4},
        {{0, 0, 5, 2, 33, 56, 1, 1, 0, 0, 1}, "", "010101001000000000000000000000000000000000000000000", 12819534202492296172ULL, 10787196502249561140ULL, 5},
        {{0, 0, 128, 1, 5, 7, 0, 0, 0, 0, 1}, "", "001000100000000000000000000000000000000000000000000", 6666000059268536355ULL, 4805911861000605664ULL, 6},
        {{0, 0, 128, 1, 5, 7, 0, 0, 1, 0, 1}, "", "001000100000000000000000000000000000000000000000000", 16454026766146417817ULL, 4805911861000605664ULL, 6},
        {{0, 0, 128, 1, 5, 7, 0, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 11748448838723706610ULL, 8608294418721334202ULL, 3},
        {{0, 0, 128, 1, 5, 7, 0, 1, 1, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 12262828489311664539ULL, 8608294418721334202ULL, 3},
        {{0, 1, 128, 1, 5, 3, 1, 0, 0, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 8025788308254019866ULL, 16083417565968924019ULL, 21},
        {{0, 1, 128, 1, 5, 3, 1, 0, 1, 0, 1}, "", "000000000000000000000100000000000000000000000000000", 13066494917955399248ULL, 16083417565968924019ULL, 21},
        {{0, 1, 128, 1, 5, 3, 1, 1, 0, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 13149971425112383774ULL, 238023994440490230ULL, 24},
        {{0, 1, 128, 1, 5, 3, 1, 1, 1, 0, 1}, "", "000000000000000000000000100000000000000000000000000", 6654683183670252463ULL, 238023994440490230ULL, 24},
        {{0, 0, 12, 3, 9, 33, 2, 0, 0, 0, 1}, "", "00011100000000000000000000000", 11599811809187596673ULL, 11737964939786608268ULL, 3},
        {{0, 1, 128, 255, 33, 7, 1, 0, 0, 0, 1}, "", "000000000111000000000111000000000000000111000000000", 12674177422473160627ULL, 13778555734525893098ULL, 10},
        {{0, 1, 128, 255, 33, 7, 1, 0, 1, 0, 1}, "", "000000000111000000000111000000000000000111000000000", 5993277155488783105ULL, 13778555734525893098ULL, 10},
        {{0, 1, 128, 255, 33, 7, 1, 1, 0, 0, 1}, "", "000000000000111000000000111000000000000000111000000", 7773916793754443164ULL, 1461088242762890451ULL, 13},
        {{0, 1, 128, 255, 33, 7, 1, 1, 1, 0, 1}, "", "000000000000111000000000111000000000000000111000000", 7130507849258326889ULL, 1461088242762890451ULL, 13},
        {{0, 0, 7, 255, 33, 9, 1, 0, 0, 0, 1}, "", "001000000000000000000000000000000000000000000000000", 16382227677040404285ULL, 39622159095991041ULL, 2},
        {{0, 0, 7, 255, 33, 9, 1, 1, 0, 0, 1}, "", "000100000000000000000000000000000000000000000000000", 10370790059808032476ULL, 12114757439892576760ULL, 3},
        {{0, 0, 64, 1000, 33, 3, 1, 0, 0, 0, 1}, "", "001000110000000000000000000000000000000000000000000", 10648745091571999635ULL, 15749455368920829379ULL, 6},
        {{0, 0, 64, 1000, 33, 3, 1, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 1837188670681140900ULL, 7298109988439296350ULL, 3},
        {{0, 1, 12, 2047, 9, 9, 0, 0, 0, 0, 1}, "", "000000000111000000000100000000000000000111000000000", 6345050738689581674ULL, 3777173466244869949ULL, 39},
        {{0, 1, 12, 2047, 9, 9, 0, 0, 1, 0, 1}, "", "000000000111000000000100000000000000000111000000000", 4783209968393836127ULL, 3777173466244869949ULL, 39},
        {{0, 1, 12, 2047, 9, 9, 0, 1, 0, 0, 1}, "", "000000000000111000000000100000000000000000111000000", 15639195200670028996ULL, 14169188848714352665ULL, 42},
        {{0, 1, 12, 2047, 9, 9, 0, 1, 1, 0, 1}, "", "000000000000111000000000100000000000000000111000000", 6953698278635557786ULL, 14169188848714352665ULL, 42},
        {{0, 0, 1, 64, 1, 1, 0, 0, 0, 0, 1}, "", "001000010000000000000000000000000000000000000000000", 9208647219882035944ULL, 16577631109624173454ULL, 2},
        {{0, 0, 1, 64, 1, 1, 0, 0, 1, 0, 1}, "", "001000010000000000000000000000000000000000000000000", 4605697347971320075ULL, 16577631109624173454ULL, 2},
        {{0, 0, 1, 64, 1, 1, 0, 1, 0, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 7849826500681097761ULL, 15936932857494923686ULL, 3},
        {{0, 0, 1, 64, 1, 1, 0, 1, 1, 0, 1}, "", "000100001000000000000000000000000000000000000000000", 9531791984164705635ULL, 15936932857494923686ULL, 3},
        {{0, 1, 1, 3, 1, 1, 2, 0, 0, 0, 1}, "", "00000000000000100000000000000", 5526337493907370269ULL, 12971971154274421275ULL, 14},
        {{0, 1, 1, 3, 1, 1, 2, 0, 1, 0, 1}, "", "00000000000000100000000000000", 7165520320024947346ULL, 12971971154274421275ULL, 14},
        {{0, 0, 8192, 1024, 32, 32, 0, 0, 0, 0, 1}, "n*c*h*w 8589934592 > 2**31-1; i32 addressing would wrap", "000000000000000000000000000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 1, 8192, 1024, 32, 32, 2, 0, 0, 0, 1}, "n*c*h*w 8589934592 > 2**31-1; i32 addressing would wrap", "00000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 0, 8, 64, 14, 14, 2, 1, 0, 0, 1}, "out_dtype fp32 is the upcast of a 16-bit X", "00000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 0, 8, 0, 14, 14, 0, 0, 0, 0, 1}, "c must be positive", "000000000000000000000000000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 0, 1099511627776, 1048576, 3, 7, 0, 0, 0, 0, 1}, "n*c*h*w 24211351596743786496 > 2**31-1; i32 addressing would wrap", "000000000000000000000000000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
        {{0, 1, 1000000007, 1000000009, 1000, 1, 2, 0, 0, 0, 1}, "n*c*h*w 1000000016000000063000 > 2**31-1; i32 addressing would wrap", "00000000000000000000000000000", 14695981039346656037ULL, 14695981039346656037ULL, -1},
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
        {0, 7, {0LL, 0LL, 0LL, 0LL, 1LL, -18453249189392332LL, 40LL, 1LL, 1LL, 512LL, 12LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 1LL, -5808519489758550446LL, 3LL, 80LL, -5808511793177152969LL, 3LL, 1LL, -5808506295619011914LL, 3LL, 200LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL}},
        {0, 0, {0LL, 0LL, 0LL, 0LL, 1LL, 5147429346925276826LL, 1LL, 1LL, 1LL, 1024LL, 12LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 1LL, -5808519489758550446LL, 3LL, 80LL, -5808511793177152969LL, 3LL, 1LL, -5808506295619011914LL, 3LL, 200LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL}},
        {64, 9, {0LL, 0LL, 0LL, 0LL, 1LL, -2894307339939248181LL, 3LL, 16LL, 1LL, 256LL, 13LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 1LL, -5808519489758550446LL, 3LL, 256LL, -5808511793177152969LL, 3LL, 12LL, -5808506295619011914LL, 3LL, 12LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL, 3454632406887709059LL, 3LL, 64LL}},
        {68, 22, {0LL, 0LL, 0LL, 0LL, 1LL, -3479784921401075049LL, 25LL, 3LL, 1LL, 256LL, 13LL, -5808494200991101593LL, 0LL, -5808529385363204345LL, -2139106316143081270LL, 0LL, 7686723154774465937LL, -6866473584928844665LL, 0LL, -2399785712981882460LL, -5808495300502729804LL, 0LL, -5808530484874832556LL, 7890877944845329268LL, 0LL, 4824488397484060564LL, -3151002267963904577LL, 0LL, 2788547088749765438LL, -5808513992200409391LL, 3LL, 4LL, -5808519489758550446LL, 3LL, 3LL, -5808511793177152969LL, 3LL, 112LL, -5808506295619011914LL, 3LL, 112LL, -4398048603015649735LL, 4LL, -4398048603015649735LL, 6861588876240739966LL, 3LL, 0LL, 3454632406887709059LL, 3LL, 2048LL}},
    };
    return s_plans;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_infer_test_vectors
