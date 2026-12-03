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
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b1024_v8_u4_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=7df0c0eb06339c3717f14acdcd02b983419d0b76;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b1024_v8_u4_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=cff30e1aeac65d9c3bceadd46a4c1ebe3ab9308b;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v1_u4_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=363a1f5bfc29e51bf0b2421ea2d328f7a6e6f59b;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v1_u4_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=ed7ec09e864b06f74b4a914e8dd7588732d225eb;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v8_u2_al_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=5b97956e9e500e124cdf13a2a2340ed5c3b565dd;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b128_v8_u2_al_dyn_of32", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=8b2ec38dddcdcda3e531aabecc1d487124f29260;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_flat_infer_f16_b256_v8_u2_dyn", "dtype=fp16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=32ee4567af5a83d5faa028b8b4eba406c53ee9ac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_fwd_f16_N1C2H1W1_b512_v8_cpb2_dyn", "dtype=fp16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=6d6e022d12f62bdd800a8fd50891f6367fe8bce9;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_fwd_f16_N1C2H1W1_b512_v8_cpb2_dyn_of32", "dtype=fp16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=e77ad247ee7ec91363c713c23a3a6301ddb9a035;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=aae8ae6d8d6921707765e8bb7326bbd6784a6ee0;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx16_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=01b29a897c02c3d1ae8f0e6160b73cc50ccd96e1;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=09977e906d9f2f37c57bc90da5624b079a07ca31;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx1_v1_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=cae3667ff2c793116e6b76028b2873d592ffcdc4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=5a975c6fa23c9390b90cea1c640e0be78740ff9c;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx32_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=abf73a2f62bc9734cb66eb22f72b9b0046bbed78;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=25c23797966d304fe9fe4ef81c075996b1350cb9;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx4_v8_u4_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=2ca439e23044f6058b3900d4fbcb13f182456b8e;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=ed6f21163177e1dae6724a769530bea86270e061;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp16", "rocke_batchnorm2d_nhwc_infer_infer_f16_b256_tx8_v8_u8_of32", "dtype=fp16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=844f4dc49170b3878991ac4973a862226b8437ae;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b1024_v8_u4_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=db50ff5220463ac862bd62b373d111f37fcd9f6c;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b1024_v8_u4_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=a573d63d1fb35f60a3e6a4d63788c74a9d9f3c9d;block_size=1024;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v1_u4_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=1b509bbb92cb926c9d3b43bfa7bd4f6edb6cf508;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v1_u4_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=4df58fae73b56a6d3460d5f5116d41a53a0d3cf6;block_size=128;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v8_u2_al_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=f936163cf6c3d6dc0e149c6efdbdf719360334f3;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b128_v8_u2_al_dyn_of32", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=deb9a42938f0694f73ca1fc43e6f5e350b4683ad;block_size=128;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=1;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_flat_infer_bf16_b256_v8_u2_dyn", "dtype=bf16;kernel_family=flat;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=44dfcc134af4598d8cfca70e849909af08cba62a;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_fwd_bf16_N1C2H1W1_b512_v8_cpb2_dyn", "dtype=bf16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=039b496bfa304213634da519f89937edebdb6cea;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_fwd_bf16_N1C2H1W1_b512_v8_cpb2_dyn_of32", "dtype=bf16;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=fp32;wave_size=64;instance_id=a315ec3b72f34086ac87c09e7b357b9daef6cdec;block_size=512;vec=8;channels_per_block=2;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=9cebebdee82e723101403b6d00868101cc886cf2;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx16_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1ababaa864535f722b39b25ee168af0e0485e178;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=f2f6de8c426239397dd2f4edde1f439cddd517d4;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx1_v1_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=315759389c71f5a2c9fa72e0965d9516284b986f;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=81fda0251ac2f8cb38a0d1d16460a8568382df1b;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx32_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=1338cb315a38c1e3544d5d9edd6cb704d872bcac;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=a4396f7164c0c5c81db7737a33d7a14597c3cb78;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx4_v8_u4_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=ef2747cd56e0e92acaa9d7028967da694b6711ce;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=4;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=bfcdbbab397c4edd0a53c043cab72a2e64b39fc5;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"bf16", "rocke_batchnorm2d_nhwc_infer_infer_bf16_b256_tx8_v8_u8_of32", "dtype=bf16;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=fp32;wave_size=64;instance_id=a73946acd28b5bef2a1ca27bc4c22e6f5ba982f7;block_size=256;vec=8;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=8;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N1C1H1W1_b1024_v2_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=449212457a8a42840e5cfe648369b626ec2e03f9;block_size=1024;vec=2;channels_per_block=1;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N1C1H1W1_b1024_v4_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=5796d83145ddbfb5ce35fed0177bedf624637a55;block_size=1024;vec=4;channels_per_block=1;n_groups=1;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N8C1H1W1_b1024_v4_ng8_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=6590bf22efa9f573a1ff24c92bfda80eb05b715a;block_size=1024;vec=4;channels_per_block=1;n_groups=8;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_fwd_f32_N8C2H1W1_b512_v2_cpb2_ng8_dyn", "dtype=fp32;kernel_family=dyn;mode=infer;role=main;helper=0;layout=NCHW;out_dtype=same;wave_size=64;instance_id=a88314ddc2105ca062f621bd2d37d410be68abb6;block_size=512;vec=2;channels_per_block=2;n_groups=8;fast_reduce=0;unroll=0;aligned=0;tx=0;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx16_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=97c20204fad0f061dfa310764ef984c99ec32d4d;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=16;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx1_v1_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=806a4a291e3487de7b62897f831754d2739c14f9;block_size=256;vec=1;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=1;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx32_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=7297231a0dd357fde0b218bef51fb3a0be9c0d63;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=32;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx64_v4_u2", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=e598ec6fc6b28802acf98baac214cd0d755f148b;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=2;aligned=0;tx=64;regs=0;waves=0;cpw=0;npw=0;slots=0"},
        {"fp32", "rocke_batchnorm2d_nhwc_infer_infer_f32_b256_tx8_v4_u4", "dtype=fp32;kernel_family=nhwc;mode=infer;role=infer;helper=0;layout=NHWC;out_dtype=same;wave_size=64;instance_id=68d31bc5e75722abb28cd958b779fc3ef2552c96;block_size=256;vec=4;channels_per_block=0;n_groups=0;fast_reduce=0;unroll=4;aligned=0;tx=8;regs=0;waves=0;cpw=0;npw=0;slots=0"},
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
/// order, with FNV-1a 64 (each as 8 little-endian bytes).
struct ServedRow
{
    ProblemValues problem;
    const char* refusal;
    const char* served;
    uint64_t digest;
};

inline const std::vector<ServedRow>& servedMatrix()
{
    static const std::vector<ServedRow> s_rows{
        {{0, 0, 1, 80, 1, 200, 1, 0, 0, 0, 1}, "", "1010100100000000000", 11408438040750619284ULL},
        {{0, 0, 1, 80, 1, 200, 1, 0, 1, 0, 1}, "", "1010100100000000000", 17011036542709826751ULL},
        {{0, 0, 1, 80, 1, 200, 1, 1, 0, 0, 1}, "", "0101010010000000000", 16332710208254895386ULL},
        {{0, 0, 1, 80, 1, 200, 1, 1, 1, 0, 1}, "", "0101010010000000000", 5941509937085007256ULL},
        {{0, 0, 1, 80, 1, 400, 1, 0, 0, 0, 1}, "", "1010100100000000000", 14628009193096932617ULL},
        {{0, 0, 1, 80, 1, 400, 1, 0, 1, 0, 1}, "", "1010100100000000000", 1123750705363831634ULL},
        {{0, 0, 1, 80, 1, 400, 1, 1, 0, 0, 1}, "", "0101010010000000000", 11026756700374084447ULL},
        {{0, 0, 1, 80, 1, 400, 1, 1, 1, 0, 1}, "", "0101010010000000000", 7691508263019054665ULL},
        {{0, 0, 16, 80, 1, 200, 1, 0, 0, 0, 1}, "", "1010100100000000000", 11824803476766090092ULL},
        {{0, 0, 16, 80, 1, 200, 1, 0, 1, 0, 1}, "", "1010100100000000000", 4653862176371477563ULL},
        {{0, 0, 16, 80, 1, 200, 1, 1, 0, 0, 1}, "", "0101010010000000000", 16458471718159354004ULL},
        {{0, 0, 16, 80, 1, 200, 1, 1, 1, 0, 1}, "", "0101010010000000000", 5918686569576294263ULL},
        {{0, 0, 16, 80, 1, 400, 1, 0, 0, 0, 1}, "", "1010100100000000000", 1052212945103840802ULL},
        {{0, 0, 16, 80, 1, 400, 1, 0, 1, 0, 1}, "", "1010100100000000000", 12214908734472413822ULL},
        {{0, 0, 16, 80, 1, 400, 1, 1, 0, 0, 1}, "", "0101010010000000000", 11947667486585791833ULL},
        {{0, 0, 16, 80, 1, 400, 1, 1, 1, 0, 1}, "", "0101010010000000000", 4252596557600740686ULL},
        {{0, 0, 2, 3, 1, 1, 0, 0, 0, 0, 1}, "", "0010000000000000000", 8530149259078035663ULL},
        {{0, 0, 2, 3, 1, 1, 0, 0, 1, 0, 1}, "", "0010000000000000000", 2987567858617463277ULL},
        {{0, 0, 2, 3, 1, 1, 0, 1, 0, 0, 1}, "", "0001000000000000000", 14317367162357909609ULL},
        {{0, 0, 2, 3, 1, 1, 0, 1, 1, 0, 1}, "", "0001000000000000000", 12763485161648572186ULL},
        {{0, 0, 1, 512, 14, 7, 0, 0, 0, 0, 1}, "", "0010001100000000000", 16943971815690476033ULL},
        {{0, 0, 1, 512, 14, 7, 0, 0, 1, 0, 1}, "", "0010001100000000000", 647408069339103191ULL},
        {{0, 0, 1, 512, 14, 7, 0, 1, 0, 0, 1}, "", "0001000010000000000", 6690559485687805932ULL},
        {{0, 0, 1, 512, 14, 7, 0, 1, 1, 0, 1}, "", "0001000010000000000", 706599617799289900ULL},
        {{0, 0, 1, 1024, 28, 7, 0, 0, 0, 0, 1}, "", "0010001100000000000", 6950351967060621255ULL},
        {{0, 0, 1, 1024, 28, 7, 0, 0, 1, 0, 1}, "", "0010001100000000000", 13682895758600873474ULL},
        {{0, 0, 1, 1024, 28, 7, 0, 1, 0, 0, 1}, "", "0001000010000000000", 14367270778801257896ULL},
        {{0, 0, 1, 1024, 28, 7, 0, 1, 1, 0, 1}, "", "0001000010000000000", 2531815846032344861ULL},
        {{0, 0, 1, 256, 56, 56, 0, 0, 0, 0, 1}, "", "1010100100000000000", 11735926302010080182ULL},
        {{0, 0, 1, 256, 56, 56, 0, 0, 1, 0, 1}, "", "1010100100000000000", 2900637525317904983ULL},
        {{0, 0, 1, 256, 56, 56, 0, 1, 0, 0, 1}, "", "0101010010000000000", 13109867355800424425ULL},
        {{0, 0, 1, 256, 56, 56, 0, 1, 1, 0, 1}, "", "0101010010000000000", 12037116055914631644ULL},
        {{0, 0, 1, 128, 128, 128, 0, 0, 0, 0, 1}, "", "1010100100000000000", 11600016405824574014ULL},
        {{0, 0, 1, 128, 128, 128, 0, 0, 1, 0, 1}, "", "1010100100000000000", 10580046837517718570ULL},
        {{0, 0, 1, 128, 128, 128, 0, 1, 0, 0, 1}, "", "0101010010000000000", 14913559674285652268ULL},
        {{0, 0, 1, 128, 128, 128, 0, 1, 1, 0, 1}, "", "0101010010000000000", 13512503926783509532ULL},
        {{0, 0, 1, 230, 896, 28, 0, 0, 0, 0, 1}, "", "1010100100000000000", 7632161263937926860ULL},
        {{0, 0, 1, 230, 896, 28, 0, 0, 1, 0, 1}, "", "1010100100000000000", 18209875289184840767ULL},
        {{0, 0, 1, 230, 896, 28, 0, 1, 0, 0, 1}, "", "0101010010000000000", 10514434913306416520ULL},
        {{0, 0, 1, 230, 896, 28, 0, 1, 1, 0, 1}, "", "0101010010000000000", 2665218560919356749ULL},
        {{0, 0, 1, 64, 512, 512, 0, 0, 0, 0, 1}, "", "1010100100000000000", 16076092481986137652ULL},
        {{0, 0, 1, 64, 512, 512, 0, 0, 1, 0, 1}, "", "1010100100000000000", 4974513140568823934ULL},
        {{0, 0, 1, 64, 512, 512, 0, 1, 0, 0, 1}, "", "0101010010000000000", 17396058494913567090ULL},
        {{0, 0, 1, 64, 512, 512, 0, 1, 1, 0, 1}, "", "0101010010000000000", 4539459910094495143ULL},
        {{0, 0, 8, 2048, 128, 128, 0, 0, 0, 0, 1}, "", "1010100100000000000", 4537192259639416117ULL},
        {{0, 0, 8, 2048, 128, 128, 0, 0, 1, 0, 1}, "", "1010100100000000000", 451449743677476453ULL},
        {{0, 0, 8, 2048, 128, 128, 0, 1, 0, 0, 1}, "", "0101010010000000000", 15388264009659801542ULL},
        {{0, 0, 8, 2048, 128, 128, 0, 1, 1, 0, 1}, "", "0101010010000000000", 13192666730686291204ULL},
        {{0, 0, 2, 3, 1, 1, 2, 0, 0, 0, 1}, "", "110000000", 11746179392547811407ULL},
        {{0, 0, 2, 3, 1, 1, 2, 0, 1, 0, 1}, "", "110000000", 1551997122263176084ULL},
        {{0, 0, 1, 2048, 20, 20, 2, 0, 0, 0, 1}, "", "110000000", 4199682194065648820ULL},
        {{0, 0, 1, 2048, 20, 20, 2, 0, 1, 0, 1}, "", "110000000", 75763668710686796ULL},
        {{0, 0, 8, 512, 20, 20, 2, 0, 0, 0, 1}, "", "111100000", 13373551793544418220ULL},
        {{0, 0, 8, 512, 20, 20, 2, 0, 1, 0, 1}, "", "111100000", 7946487618719585727ULL},
        {{0, 0, 1, 512, 80, 80, 2, 0, 0, 0, 1}, "", "110000000", 9489984904048890118ULL},
        {{0, 0, 1, 512, 80, 80, 2, 0, 1, 0, 1}, "", "110000000", 3216561324877023765ULL},
        {{0, 0, 8, 2048, 20, 20, 2, 0, 0, 0, 1}, "", "111100000", 14082667301080940829ULL},
        {{0, 0, 8, 2048, 20, 20, 2, 0, 1, 0, 1}, "", "111100000", 14167781679350201172ULL},
        {{0, 0, 8, 512, 50, 50, 2, 0, 0, 0, 1}, "", "111100000", 8988314553926128291ULL},
        {{0, 0, 8, 512, 50, 50, 2, 0, 1, 0, 1}, "", "111100000", 1450212627407588626ULL},
        {{0, 0, 8, 512, 80, 80, 2, 0, 0, 0, 1}, "", "111100000", 14520511870906160728ULL},
        {{0, 0, 8, 512, 80, 80, 2, 0, 1, 0, 1}, "", "111100000", 1909403962030597190ULL},
        {{0, 0, 8, 64, 400, 400, 2, 0, 0, 0, 1}, "", "111100000", 12682697198999872467ULL},
        {{0, 0, 8, 64, 400, 400, 2, 0, 1, 0, 1}, "", "111100000", 17625252973196799559ULL},
        {{0, 1, 1, 256, 12, 12, 0, 0, 0, 0, 1}, "", "0000000001010101010", 18369745961587620248ULL},
        {{0, 1, 1, 256, 12, 12, 0, 0, 1, 0, 1}, "", "0000000001010101010", 4280217530289234612ULL},
        {{0, 1, 1, 256, 12, 12, 0, 1, 0, 0, 1}, "", "0000000000101010101", 11162788443999241797ULL},
        {{0, 1, 1, 256, 12, 12, 0, 1, 1, 0, 1}, "", "0000000000101010101", 971741617597853125ULL},
        {{0, 1, 4, 3, 112, 112, 0, 0, 0, 0, 1}, "", "0000000000010000000", 8134566629273273677ULL},
        {{0, 1, 4, 3, 112, 112, 0, 0, 1, 0, 1}, "", "0000000000010000000", 18003192824880033582ULL},
        {{0, 1, 4, 3, 112, 112, 0, 1, 0, 0, 1}, "", "0000000000001000000", 17767400291421256446ULL},
        {{0, 1, 4, 3, 112, 112, 0, 1, 1, 0, 1}, "", "0000000000001000000", 7405699692435845573ULL},
        {{0, 1, 1, 512, 24, 24, 0, 0, 0, 0, 1}, "", "0000000001010101010", 15381501487385930397ULL},
        {{0, 1, 1, 512, 24, 24, 0, 0, 1, 0, 1}, "", "0000000001010101010", 3245193449224008594ULL},
        {{0, 1, 1, 512, 24, 24, 0, 1, 0, 0, 1}, "", "0000000000101010101", 9319217124624935040ULL},
        {{0, 1, 1, 512, 24, 24, 0, 1, 1, 0, 1}, "", "0000000000101010101", 16549873304406622248ULL},
        {{0, 1, 1, 192, 60, 60, 0, 0, 0, 0, 1}, "", "0000000001010101010", 12588056946386172432ULL},
        {{0, 1, 1, 192, 60, 60, 0, 0, 1, 0, 1}, "", "0000000001010101010", 12863609404048162019ULL},
        {{0, 1, 1, 192, 60, 60, 0, 1, 0, 0, 1}, "", "0000000000101010101", 3855294280535591250ULL},
        {{0, 1, 1, 192, 60, 60, 0, 1, 1, 0, 1}, "", "0000000000101010101", 9944694223085036657ULL},
        {{0, 1, 64, 256, 15, 15, 0, 0, 0, 0, 1}, "", "0000000001010101010", 9124559844973682102ULL},
        {{0, 1, 64, 256, 15, 15, 0, 0, 1, 0, 1}, "", "0000000001010101010", 8355510332100338413ULL},
        {{0, 1, 64, 256, 15, 15, 0, 1, 0, 0, 1}, "", "0000000000101010101", 2246152670400917054ULL},
        {{0, 1, 64, 256, 15, 15, 0, 1, 1, 0, 1}, "", "0000000000101010101", 3403412865950893251ULL},
        {{0, 1, 64, 64, 60, 60, 0, 0, 0, 0, 1}, "", "0000000000010001010", 3974064783999054900ULL},
        {{0, 1, 64, 64, 60, 60, 0, 0, 1, 0, 1}, "", "0000000000010001010", 9627296448893483432ULL},
        {{0, 1, 64, 64, 60, 60, 0, 1, 0, 0, 1}, "", "0000000000001000101", 5966095752717709304ULL},
        {{0, 1, 64, 64, 60, 60, 0, 1, 1, 0, 1}, "", "0000000000001000101", 16628670090531830392ULL},
        {{0, 1, 64, 256, 48, 48, 0, 0, 0, 0, 1}, "", "0000000001010101010", 9740182835524547226ULL},
        {{0, 1, 64, 256, 48, 48, 0, 0, 1, 0, 1}, "", "0000000001010101010", 17719844123231138292ULL},
        {{0, 1, 64, 256, 48, 48, 0, 1, 0, 0, 1}, "", "0000000000101010101", 7331042196670996955ULL},
        {{0, 1, 64, 256, 48, 48, 0, 1, 1, 0, 1}, "", "0000000000101010101", 11176643488630206250ULL},
        {{0, 1, 64, 192, 120, 120, 0, 0, 0, 0, 1}, "", "0000000001010101010", 2828129645065570513ULL},
        {{0, 1, 64, 192, 120, 120, 0, 0, 1, 0, 1}, "", "0000000001010101010", 8205623584407470509ULL},
        {{0, 1, 64, 192, 120, 120, 0, 1, 0, 0, 1}, "", "0000000000101010101", 2206502482341286313ULL},
        {{0, 1, 64, 192, 120, 120, 0, 1, 1, 0, 1}, "", "0000000000101010101", 15771137172875305373ULL},
        {{0, 1, 1, 256, 12, 12, 2, 0, 0, 0, 1}, "", "000011111", 3122564043409007629ULL},
        {{0, 1, 1, 256, 12, 12, 2, 0, 1, 0, 1}, "", "000011111", 2515177673206067170ULL},
        {{0, 1, 1, 64, 48, 48, 2, 0, 0, 0, 1}, "", "000011001", 5422920641852907743ULL},
        {{0, 1, 1, 64, 48, 48, 2, 0, 1, 0, 1}, "", "000011001", 361309058641660383ULL},
        {{0, 1, 128, 33, 7, 7, 2, 0, 0, 0, 1}, "", "000001000", 1315417405068302904ULL},
        {{0, 1, 128, 33, 7, 7, 2, 0, 1, 0, 1}, "", "000001000", 5705103652948880781ULL},
        {{0, 1, 1, 192, 48, 48, 2, 0, 0, 0, 1}, "", "000011111", 8369642169557274141ULL},
        {{0, 1, 1, 192, 48, 48, 2, 0, 1, 0, 1}, "", "000011111", 5390036080200449796ULL},
        {{0, 1, 64, 256, 12, 12, 2, 0, 0, 0, 1}, "", "000011111", 13461800172734119988ULL},
        {{0, 1, 64, 256, 12, 12, 2, 0, 1, 0, 1}, "", "000011111", 15207907669210798978ULL},
        {{0, 1, 64, 256, 24, 24, 2, 0, 0, 0, 1}, "", "000011111", 16963060654672327456ULL},
        {{0, 1, 64, 256, 24, 24, 2, 0, 1, 0, 1}, "", "000011111", 15925945831132466435ULL},
        {{0, 1, 64, 768, 24, 24, 2, 0, 0, 0, 1}, "", "000011111", 7771449914919333427ULL},
        {{0, 1, 64, 768, 24, 24, 2, 0, 1, 0, 1}, "", "000011111", 353578800585824096ULL},
        {{0, 1, 64, 192, 120, 120, 2, 0, 0, 0, 1}, "", "000011111", 18229811693802741043ULL},
        {{0, 1, 64, 192, 120, 120, 2, 0, 1, 0, 1}, "", "000011111", 1123914542530767227ULL},
        {{0, 1, 64, 17, 1, 3, 1, 0, 0, 0, 1}, "", "0000000000010000000", 16704913541200891064ULL},
        {{0, 1, 64, 17, 1, 3, 1, 0, 1, 0, 1}, "", "0000000000010000000", 385842423745306875ULL},
        {{0, 1, 64, 17, 1, 3, 1, 1, 0, 0, 1}, "", "0000000000001000000", 16838904162106828903ULL},
        {{0, 1, 64, 17, 1, 3, 1, 1, 1, 0, 1}, "", "0000000000001000000", 14377876615569682132ULL},
        {{0, 1, 12, 7, 3, 9, 0, 0, 0, 0, 1}, "", "0000000000010000000", 8933567573225647339ULL},
        {{0, 1, 12, 7, 3, 9, 0, 0, 1, 0, 1}, "", "0000000000010000000", 16906802076808625523ULL},
        {{0, 1, 12, 7, 3, 9, 0, 1, 0, 0, 1}, "", "0000000000001000000", 6665832191954394692ULL},
        {{0, 1, 12, 7, 3, 9, 0, 1, 1, 0, 1}, "", "0000000000001000000", 2679647423334230645ULL},
        {{0, 0, 31, 255, 1, 7, 1, 0, 0, 0, 1}, "", "0010000000000000000", 8286799651028571079ULL},
        {{0, 0, 31, 255, 1, 7, 1, 1, 0, 0, 1}, "", "0001000000000000000", 5305729221592610634ULL},
        {{0, 0, 100, 3, 9, 9, 2, 0, 0, 0, 1}, "", "110000000", 15005506740129422485ULL},
        {{0, 1, 33, 17, 33, 5, 2, 0, 0, 0, 1}, "", "000001000", 11349524421241159155ULL},
        {{0, 1, 33, 17, 33, 5, 2, 0, 1, 0, 1}, "", "000001000", 14763176981151090398ULL},
        {{0, 0, 31, 255, 14, 28, 1, 0, 0, 0, 1}, "", "1010100000000000000", 16152507087678970190ULL},
        {{0, 0, 31, 255, 14, 28, 1, 0, 1, 0, 1}, "", "1010100000000000000", 6392873556813856454ULL},
        {{0, 0, 31, 255, 14, 28, 1, 1, 0, 0, 1}, "", "0101010000000000000", 15338174412011356762ULL},
        {{0, 0, 31, 255, 14, 28, 1, 1, 1, 0, 1}, "", "0101010000000000000", 1967282371228968742ULL},
        {{0, 0, 12, 5, 1, 7, 0, 0, 0, 0, 1}, "", "0010000000000000000", 1328203946102735861ULL},
        {{0, 0, 12, 5, 1, 7, 0, 0, 1, 0, 1}, "", "0010000000000000000", 16125893349904204381ULL},
        {{0, 0, 12, 5, 1, 7, 0, 1, 0, 0, 1}, "", "0001000000000000000", 9991565407395521666ULL},
        {{0, 0, 12, 5, 1, 7, 0, 1, 1, 0, 1}, "", "0001000000000000000", 12697386928618590576ULL},
        {{0, 1, 127, 96, 3, 33, 0, 0, 0, 0, 1}, "", "0000000001010001010", 521978991119074606ULL},
        {{0, 1, 127, 96, 3, 33, 0, 0, 1, 0, 1}, "", "0000000001010001010", 2580713001237996463ULL},
        {{0, 1, 127, 96, 3, 33, 0, 1, 0, 0, 1}, "", "0000000000101000101", 9497053952779812345ULL},
        {{0, 1, 127, 96, 3, 33, 0, 1, 1, 0, 1}, "", "0000000000101000101", 3495804860809121859ULL},
        {{0, 1, 128, 3, 13, 1, 0, 0, 0, 0, 1}, "", "0000000000010000000", 17004901969040555118ULL},
        {{0, 1, 128, 3, 13, 1, 0, 1, 0, 0, 1}, "", "0000000000001000000", 105666786243131471ULL},
        {{0, 1, 100, 129, 1, 14, 1, 0, 0, 0, 1}, "", "0000000000010000000", 5149204432114039185ULL},
        {{0, 1, 100, 129, 1, 14, 1, 1, 0, 0, 1}, "", "0000000000001000000", 13584757506375246098ULL},
        {{0, 0, 127, 2047, 14, 56, 2, 0, 0, 0, 1}, "", "110000000", 8345470342402295951ULL},
        {{0, 0, 127, 2047, 14, 56, 2, 0, 1, 0, 1}, "", "110000000", 6932749422518645808ULL},
        {{0, 0, 12, 5, 1, 3, 1, 0, 0, 0, 1}, "", "0010000000000000000", 13100192929358050264ULL},
        {{0, 0, 12, 5, 1, 3, 1, 1, 0, 0, 1}, "", "0001000000000000000", 3362628758462762046ULL},
        {{0, 0, 100, 17, 9, 9, 2, 0, 0, 0, 1}, "", "110000000", 6537626375894529589ULL},
        {{0, 0, 100, 17, 9, 9, 2, 0, 1, 0, 1}, "", "110000000", 11780523310965356901ULL},
        {{0, 0, 100, 1, 5, 17, 0, 0, 0, 0, 1}, "", "0010000000000000000", 4256395568998403102ULL},
        {{0, 0, 100, 1, 5, 17, 0, 1, 0, 0, 1}, "", "0001000000000000000", 16170241473619882869ULL},
        {{0, 0, 100, 129, 1, 14, 1, 0, 0, 0, 1}, "", "0010001000000000000", 2339866995031007584ULL},
        {{0, 0, 100, 129, 1, 14, 1, 1, 0, 0, 1}, "", "0001000000000000000", 1590327110237972143ULL},
        {{0, 1, 127, 7, 28, 9, 1, 0, 0, 0, 1}, "", "0000000000010000000", 279798374124560715ULL},
        {{0, 1, 127, 7, 28, 9, 1, 1, 0, 0, 1}, "", "0000000000001000000", 10307789815367480473ULL},
        {{0, 1, 31, 255, 13, 7, 0, 0, 0, 0, 1}, "", "0000000000010000000", 14036498560170173468ULL},
        {{0, 1, 31, 255, 13, 7, 0, 1, 0, 0, 1}, "", "0000000000001000000", 8119671140761679373ULL},
        {{0, 1, 127, 2047, 5, 14, 0, 0, 0, 0, 1}, "", "0000000000010000000", 2454635062237759261ULL},
        {{0, 1, 127, 2047, 5, 14, 0, 1, 0, 0, 1}, "", "0000000000001000000", 1874163750236460859ULL},
        {{0, 1, 3, 5, 28, 3, 0, 0, 0, 0, 1}, "", "0000000000010000000", 8293605732201618805ULL},
        {{0, 1, 3, 5, 28, 3, 0, 1, 0, 0, 1}, "", "0000000000001000000", 5442194187146284636ULL},
        {{0, 1, 5, 96, 28, 28, 1, 0, 0, 0, 1}, "", "0000000001010001010", 10586016440508917459ULL},
        {{0, 1, 5, 96, 28, 28, 1, 1, 0, 0, 1}, "", "0000000000101000101", 15437446726428384495ULL},
        {{0, 0, 1, 1, 7, 56, 2, 0, 0, 0, 1}, "", "110000000", 8400947473975454221ULL},
        {{0, 0, 127, 96, 28, 7, 0, 0, 0, 0, 1}, "", "0010001100000000000", 3818175969550567044ULL},
        {{0, 0, 127, 96, 28, 7, 0, 1, 0, 0, 1}, "", "0001000010000000000", 2458389068177813229ULL},
        {{0, 0, 2, 1, 9, 33, 1, 0, 0, 0, 1}, "", "0010000000000000000", 6655550750434154686ULL},
        {{0, 0, 2, 1, 9, 33, 1, 0, 1, 0, 1}, "", "0010000000000000000", 16572546106895143402ULL},
        {{0, 0, 2, 1, 9, 33, 1, 1, 0, 0, 1}, "", "0001000000000000000", 8159802922653782794ULL},
        {{0, 0, 2, 1, 9, 33, 1, 1, 1, 0, 1}, "", "0001000000000000000", 4627380442949785107ULL},
        {{0, 1, 33, 7, 13, 7, 2, 0, 0, 0, 1}, "", "000001000", 12851843534061525343ULL},
        {{0, 1, 33, 7, 13, 7, 2, 0, 1, 0, 1}, "", "000001000", 4846653088137039150ULL},
        {{0, 1, 2, 31, 5, 56, 2, 0, 0, 0, 1}, "", "000001000", 15765439811680392169ULL},
        {{0, 1, 2, 3, 7, 7, 2, 0, 0, 0, 1}, "", "000001000", 14690672031140159355ULL},
        {{0, 1, 2, 3, 7, 7, 2, 0, 1, 0, 1}, "", "000001000", 822994426825918048ULL},
        {{0, 1, 12, 1, 1, 1, 1, 0, 0, 0, 1}, "", "0000000000010000000", 2097922191420597619ULL},
        {{0, 1, 12, 1, 1, 1, 1, 1, 0, 0, 1}, "", "0000000000001000000", 9422431388496300920ULL},
        {{0, 1, 127, 1, 14, 17, 1, 0, 0, 0, 1}, "", "0000000000010000000", 14498114368070229184ULL},
        {{0, 1, 127, 1, 14, 17, 1, 1, 0, 0, 1}, "", "0000000000001000000", 6128792533045400184ULL},
        {{0, 0, 64, 3, 1, 1, 2, 0, 0, 0, 1}, "", "111000000", 6131058436646906894ULL},
        {{0, 1, 12, 1, 5, 7, 1, 0, 0, 0, 1}, "", "0000000000010000000", 16456444159852666000ULL},
        {{0, 1, 12, 1, 5, 7, 1, 0, 1, 0, 1}, "", "0000000000010000000", 13235470255233034764ULL},
        {{0, 1, 12, 1, 5, 7, 1, 1, 0, 0, 1}, "", "0000000000001000000", 10972168345622862034ULL},
        {{0, 1, 12, 1, 5, 7, 1, 1, 1, 0, 1}, "", "0000000000001000000", 5741136658296222953ULL},
        {{0, 0, 127, 7, 13, 33, 2, 0, 0, 0, 1}, "", "110000000", 14067152977378584857ULL},
        {{0, 0, 128, 2047, 7, 9, 1, 0, 0, 0, 1}, "", "0010001000000000000", 7277182800783232154ULL},
        {{0, 0, 128, 2047, 7, 9, 1, 1, 0, 0, 1}, "", "0001000000000000000", 8259266785724122624ULL},
        {{0, 0, 5, 2, 33, 56, 1, 0, 0, 0, 1}, "", "1010100100000000000", 17527559224053816772ULL},
        {{0, 0, 5, 2, 33, 56, 1, 1, 0, 0, 1}, "", "0101010010000000000", 13715117442110346178ULL},
        {{0, 0, 128, 1, 5, 7, 0, 0, 0, 0, 1}, "", "0010001000000000000", 6666000059268536355ULL},
        {{0, 0, 128, 1, 5, 7, 0, 0, 1, 0, 1}, "", "0010001000000000000", 16454026766146417817ULL},
        {{0, 0, 128, 1, 5, 7, 0, 1, 0, 0, 1}, "", "0001000000000000000", 11748448838723706610ULL},
        {{0, 0, 128, 1, 5, 7, 0, 1, 1, 0, 1}, "", "0001000000000000000", 12262828489311664539ULL},
        {{0, 1, 128, 1, 5, 3, 1, 0, 0, 0, 1}, "", "0000000000010000000", 8025788308254019866ULL},
        {{0, 1, 128, 1, 5, 3, 1, 0, 1, 0, 1}, "", "0000000000010000000", 13066494917955399248ULL},
        {{0, 1, 128, 1, 5, 3, 1, 1, 0, 0, 1}, "", "0000000000001000000", 13149971425112383774ULL},
        {{0, 1, 128, 1, 5, 3, 1, 1, 1, 0, 1}, "", "0000000000001000000", 6654683183670252463ULL},
        {{0, 0, 12, 3, 9, 33, 2, 0, 0, 0, 1}, "", "110000000", 7759941289991848117ULL},
        {{0, 1, 128, 255, 33, 7, 1, 0, 0, 0, 1}, "", "0000000000010000000", 12707197004187799788ULL},
        {{0, 1, 128, 255, 33, 7, 1, 0, 1, 0, 1}, "", "0000000000010000000", 15841095765350041455ULL},
        {{0, 1, 128, 255, 33, 7, 1, 1, 0, 0, 1}, "", "0000000000001000000", 11736235549623270299ULL},
        {{0, 1, 128, 255, 33, 7, 1, 1, 1, 0, 1}, "", "0000000000001000000", 11527294058816886722ULL},
        {{0, 0, 7, 255, 33, 9, 1, 0, 0, 0, 1}, "", "0010000000000000000", 16382227677040404285ULL},
        {{0, 0, 7, 255, 33, 9, 1, 1, 0, 0, 1}, "", "0001000000000000000", 10370790059808032476ULL},
        {{0, 0, 64, 1000, 33, 3, 1, 0, 0, 0, 1}, "", "0010001100000000000", 16388413136674338275ULL},
        {{0, 0, 64, 1000, 33, 3, 1, 1, 0, 0, 1}, "", "0001000010000000000", 12880523486847112039ULL},
        {{0, 1, 12, 2047, 9, 9, 0, 0, 0, 0, 1}, "", "0000000000010000000", 10710817746292425992ULL},
        {{0, 1, 12, 2047, 9, 9, 0, 0, 1, 0, 1}, "", "0000000000010000000", 5741988987712109752ULL},
        {{0, 1, 12, 2047, 9, 9, 0, 1, 0, 0, 1}, "", "0000000000001000000", 10827315408965167757ULL},
        {{0, 1, 12, 2047, 9, 9, 0, 1, 1, 0, 1}, "", "0000000000001000000", 11965218208177541104ULL},
        {{0, 0, 1, 64, 1, 1, 0, 0, 0, 0, 1}, "", "0010000100000000000", 18233197969223602222ULL},
        {{0, 0, 1, 64, 1, 1, 0, 0, 1, 0, 1}, "", "0010000100000000000", 2274610995293614745ULL},
        {{0, 0, 1, 64, 1, 1, 0, 1, 0, 0, 1}, "", "0001000010000000000", 7664410972332338660ULL},
        {{0, 0, 1, 64, 1, 1, 0, 1, 1, 0, 1}, "", "0001000010000000000", 13372106072562657970ULL},
        {{0, 1, 1, 3, 1, 1, 2, 0, 0, 0, 1}, "", "000001000", 5526337493907370269ULL},
        {{0, 1, 1, 3, 1, 1, 2, 0, 1, 0, 1}, "", "000001000", 7165520320024947346ULL},
        {{0, 0, 8192, 1024, 32, 32, 0, 0, 0, 0, 1}, "n*c*h*w must be below 2**31 (flat i32 element indexes)", "0000000000000000000", 14695981039346656037ULL},
        {{0, 1, 8192, 1024, 32, 32, 2, 0, 0, 0, 1}, "n*c*h*w must be below 2**31 (flat i32 element indexes)", "000000000", 14695981039346656037ULL},
        {{0, 0, 8, 64, 14, 14, 2, 1, 0, 0, 1}, "out_dtype fp32 is the upcast of a 16-bit X", "000000000", 14695981039346656037ULL},
        {{0, 0, 8, 0, 14, 14, 0, 0, 0, 0, 1}, "c must be positive", "0000000000000000000", 14695981039346656037ULL},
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
    };
    return s_plans;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_infer_test_vectors
