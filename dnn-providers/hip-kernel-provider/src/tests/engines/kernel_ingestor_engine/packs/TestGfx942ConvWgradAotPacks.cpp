// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file TestGfx942ConvWgradAotPacks.cpp
 * @brief A census of what hipkernel:Gfx942ConvWgradAot actually loads, read through
 *        hip_kernel_provider::kernel_ingestor_engine::discoverDescriptorSets(),
 *        which runs the provider's real typed registration before validating and
 *        loading, so a pack whose native symbols do not register drops out here
 *        rather than at first dispatch on a device.
 *
 * The expectations are rendered from the finalized emitted-bundle inventory -- the
 * documents this run wrote, after metadata resolution, the resolved-knob check and
 * engine-wide de-duplication -- not from the authored config, whose pack file stems are
 * not the pack names the loader reports.
 *
 * This file belongs to the census binary, hip_kernel_provider_census_tests, not to the
 * ordinary unit binary: every case below needs a descriptor shard and the census
 * environment. The generated matcher test is the one that stays in
 * hip_kernel_provider_tests.
 *
 * Register one entry with hkp_register_census_tests(), which documents its own
 * arguments, in src/tests/CMakeLists.txt beside hkp_verify_embedded_sources().
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

/// One architecture's row of the emitted inventory.
struct ExpectedInventory
{
    std::set<std::string> packNames;
    std::set<std::string> kernelNames;
};

/// Wildcard key: descriptors naming no architecture ship for every device, so they
/// cannot be filed under a concrete id.
constexpr const char* ARCH_WILDCARD = "*";

// The emitted inventory's names, one pair of arrays per architecture row. The rows
// build their sets from these at run time: a braced std::set<std::string> initializer
// constructs every name inside one function, which takes the compiler impractically
// long for a catalog of tens of thousands of kernels.
// clang-format off

// "gfx942"
constexpr std::array<const char*, 30> ARCH0_PACK_NAMES = {
    "hipkernel:gfx942_conv_wgrad_aot_3d_few_channels",
    "hipkernel:gfx942_conv_wgrad_aot_3d_wan_dense_fold",
    "hipkernel:gfx942_conv_wgrad_aot_3d_wan_fold",
    "hipkernel:gfx942_conv_wgrad_aot_bf16_direct_wgrad_dw_cols",
    "hipkernel:gfx942_conv_wgrad_aot_bf16_direct_wgrad_fold",
    "hipkernel:gfx942_conv_wgrad_aot_bf16_direct_wgrad_ws_reduce",
    "hipkernel:gfx942_conv_wgrad_aot_bf16_implicit",
    "hipkernel:gfx942_conv_wgrad_aot_fp16_direct_wgrad_ws_reduce",
    "hipkernel:gfx942_conv_wgrad_aot_fp16_implicit",
    "hipkernel:gfx942_conv_wgrad_aot_ncdhw_dw_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_ncdhw_grouped_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_ncdhw_igw_single_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_ncdhw_igw_split_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_ncdhw_igw_split_v2_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_ncdhw_resample",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_bf16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_fold_bf16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_fold_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_pwfts_bf16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_pwfts_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_pwts_bf16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_pwts_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_stemts_bf16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_stemts_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_ts_bf16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_native_ts_fp16",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_prep",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_tail",
    "hipkernel:gfx942_conv_wgrad_aot_nchw_transpose",
};
constexpr std::array<const char*, 464> ARCH0_KERNEL_NAMES = {
    "gfx942_conv_wgrad_aot_3d_few_channels_36c567af6cf259108aba",
    "gfx942_conv_wgrad_aot_3d_wan_3ed0fbb7337958d2b171",
    "gfx942_conv_wgrad_aot_3d_wan_41ae7fca16775a8b8453",
    "gfx942_conv_wgrad_aot_3d_wan_9e1d14c961d95fa88195",
    "gfx942_conv_wgrad_aot_3d_wan_a0dee00a6ee659f08363",
    "gfx942_conv_wgrad_aot_3d_wan_a250b330326251b69259",
    "gfx942_conv_wgrad_aot_3d_wan_dc0d0fed4563511097e0",
    "gfx942_conv_wgrad_aot_3d_wan_dense_12e2da5c70745c479f57",
    "gfx942_conv_wgrad_aot_3d_wan_ec91c61eee3c5d4193a9",
    "gfx942_conv_wgrad_aot_3d_wan_ef8930fcfe4c57fcb9ff",
    "gfx942_conv_wgrad_aot_bf16_024f843298cfa132c4ac2c48c8359f3f74daa542",
    "gfx942_conv_wgrad_aot_bf16_04172e9ac76727640d406776f7bcc919ece68638",
    "gfx942_conv_wgrad_aot_bf16_084f5b445e543320c40b90cedc568a0a7ddf59d7",
    "gfx942_conv_wgrad_aot_bf16_09a8beba410eb08b612dd146c7197ae8a3392c34",
    "gfx942_conv_wgrad_aot_bf16_14ea89dd1e7c8a2e91c5c7dc98f93c7f1bb0a764",
    "gfx942_conv_wgrad_aot_bf16_1ac5cfeeacbc8bb6b5f8fce246d798a02d6dabc7",
    "gfx942_conv_wgrad_aot_bf16_1b40536d998adf2ddc00a8cdb406eee907a350f7",
    "gfx942_conv_wgrad_aot_bf16_23c07e65d4fecd646d4790c7cfd62424e1672b0c",
    "gfx942_conv_wgrad_aot_bf16_25b44eee870aa296845944a2eb777bb1b94e1efa",
    "gfx942_conv_wgrad_aot_bf16_26139ca0fce91a1517707e9cd636faa3bb1c9ba4",
    "gfx942_conv_wgrad_aot_bf16_27f0bd7f2170d35b5236df15e173ba81fed6535d",
    "gfx942_conv_wgrad_aot_bf16_29dbf25912cc699f9aebcb3d20bd5d30178fac3d",
    "gfx942_conv_wgrad_aot_bf16_30d3adc490162703370c6de375cd871c36113554",
    "gfx942_conv_wgrad_aot_bf16_34b09200f02af89cdd7544657008bd76e8efc18e",
    "gfx942_conv_wgrad_aot_bf16_3bfe1551d9b0630c51b1de4e7b228d2170f8c2c6",
    "gfx942_conv_wgrad_aot_bf16_3dfd08231b8b9e671bb5297c766702ff852175ca",
    "gfx942_conv_wgrad_aot_bf16_409b610092d2e97649cc2178495ad7d89903215c",
    "gfx942_conv_wgrad_aot_bf16_4992d5a55cf63d0fc2f477cef7ed421fce8ca6a5",
    "gfx942_conv_wgrad_aot_bf16_54eb2f818ce7a3c950cb7ad948a97079d9483b92",
    "gfx942_conv_wgrad_aot_bf16_597a1504697b2680a6b9e37c9ea8d3645d78b156",
    "gfx942_conv_wgrad_aot_bf16_5e4f730ba6361d956ed8a39a3ffb60f9020d1f20",
    "gfx942_conv_wgrad_aot_bf16_60658eca5a1bb4de72e1b89560f379e22c469709",
    "gfx942_conv_wgrad_aot_bf16_62901a9a118e340b6daaa869e28531994820f9b8",
    "gfx942_conv_wgrad_aot_bf16_636edca4c6976d2ba2a43916eb23d2f72dff2fa5",
    "gfx942_conv_wgrad_aot_bf16_6762138dfde51262a53102e8ef41ff1bb383532c",
    "gfx942_conv_wgrad_aot_bf16_684cce66466d43b6b0b108500c8aebc713d765e0",
    "gfx942_conv_wgrad_aot_bf16_7caf5b394a265e2577d348a6babcf762b8f6fd07",
    "gfx942_conv_wgrad_aot_bf16_811554fed297aebcb072542ca9f48ab73a6c2910",
    "gfx942_conv_wgrad_aot_bf16_829736f236880fe20c133c28196c5678049ae89d",
    "gfx942_conv_wgrad_aot_bf16_89a2bead4971dcd9f31a5e65d877aafb4f6e7388",
    "gfx942_conv_wgrad_aot_bf16_937e611a3c5b9abef6dd880ae2cbab6f09ab261a",
    "gfx942_conv_wgrad_aot_bf16_9c39984111037323ca86cbe0d33537a4e3ba7380",
    "gfx942_conv_wgrad_aot_bf16_ac09760c9c3f20f2b72efd5f408257aefa7c9e79",
    "gfx942_conv_wgrad_aot_bf16_ae386af62afc9ba284de4c892da4855d0ff302b7",
    "gfx942_conv_wgrad_aot_bf16_bb112ad70f6463f1b2f93757827fd027a3765131",
    "gfx942_conv_wgrad_aot_bf16_bdb7836838ebabe26ccc99502f01f186e78e23d3",
    "gfx942_conv_wgrad_aot_bf16_c2f5e33a9dd2524a4581607af6be16d391b671fb",
    "gfx942_conv_wgrad_aot_bf16_ce44c1117d1aed0eda0da20c096e1d336d75c493",
    "gfx942_conv_wgrad_aot_bf16_d4041b64c629b4075a0fd204faf2ac0d2b48e5ee",
    "gfx942_conv_wgrad_aot_bf16_d7ea07ec6bbf04881d10858ffc289a4c1176ea09",
    "gfx942_conv_wgrad_aot_bf16_df12d2939fe72319da565d2e3c6d6e9c3a68775d",
    "gfx942_conv_wgrad_aot_bf16_e32944e575ce2203fc9e769745440ee87134ecf3",
    "gfx942_conv_wgrad_aot_bf16_e7aee6ca4565f384a13683d08e851739ee09cf49",
    "gfx942_conv_wgrad_aot_bf16_ec58d95e8d499576f9d33df44564253ca2e3c1b7",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t16x16x32_b1x2x4_pl1_sz_pf",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t2x8x8_b1x1x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t8x16x16_b2x2x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t8x8x8_b1x1x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t2x16x16_b1x1x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t2x4x16_b1x1x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t4x4x8_b1x1x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t4x8x8_b1x1x4_pl2_sz",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c16_s1_r1x7_p1_w3_sp0",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c16_s1_r1x7_p4_w9_sp0",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c16_s2_r1x7_p2_w5_sp0",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c32_s1_r1x4_p1_w5_sp0",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c32_s2_r1x4_p2_w5_sp0",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c4_s1_r4x28_p1_w3_sp16",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c8_s1_r2x14_p1_w5_sp8",
    "gfx942_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c8_s2_r2x14_p1_w3_sp4",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t32x32_k8x8_w1x2_a16_pg2_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t32x64_k4x32_w1x4_a16_pg2_split_u8b256y8",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t64x128_k8x8_w2x2_a32_pg2_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t64x64_k8x16_w2x2_a16_pg2_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t21x32_k4x112_w2x2_a16_pg1_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t32x32_k4x64_w2x2_a16_pg1_split_u8b256y8",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t32x64_k2x64_w2x2_a16_pg1_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t32x64_k4x32_w2x2_a16_pg2_split_u8b256y8",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s2x1_t16x64_k2x112_w1x4_a16_pg1_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s2x1_t21x128_k1x64_w2x4_a32_pg2_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s2x1_t21x32_k2x112_w2x2_a16_pg2_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s2x1_t32x64_k2x64_w2x2_a16_pg1_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s1x1_t16x32_k16x16_w2x2_a16_pg1_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s1x1_t16x48_k8x8_w2x1_a16_pg2_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s1x1_t16x64_k8x8_w2x2_a16_pg1_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s1x1_t7x64_k4x32_w2x2_a32_pg1_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s2x2_t14x64_k8x8_w2x2_a32_pg2_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s2x2_t16x64_k8x8_w1x4_a16_pg2_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s2x2_t7x128_k8x8_w2x2_a16_pg2_split",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s2x2_t7x32_k16x8_w4x1_a16_pg2_single",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f3x7x7_s2x2_t3x64_k8x8_w2x2_a16_pg2_split_u16b256y4",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f7x7_s2x2_t3x32_k8x16_w2x2_a16_pg2_split_u8b256y8",
    "gfx942_conv_wgrad_aot_conv3d_igw_fp16_f7x7_s2x2_t3x32_k8x8_w2x2_a16_pg2_split_u8b256y8",
    "gfx942_conv_wgrad_aot_dwcols_bf16_9692dc5298512d1db9e937dce7663b5ee7f456a7",
    "gfx942_conv_wgrad_aot_fold_bf16_f3ecc95bf61c95775821726d8f990d11670bae54",
    "gfx942_conv_wgrad_aot_fp16_00167ddc39795c8df5121558bfceea2fe05f5e65",
    "gfx942_conv_wgrad_aot_fp16_026edb6ce474002f7fb74b41af3142089960d4dd",
    "gfx942_conv_wgrad_aot_fp16_06d4c460fee25eddb843cf47cd4796836971edc4",
    "gfx942_conv_wgrad_aot_fp16_083b6639bdb71d9e20cc3030829a9b432f7d876d",
    "gfx942_conv_wgrad_aot_fp16_091c02863365619c8d5050594b07769b65c8d2a1",
    "gfx942_conv_wgrad_aot_fp16_0d76343cd8e885802edc043c834886cca7afc88c",
    "gfx942_conv_wgrad_aot_fp16_1280fdd82d16e07c77c8b746875f032afd6a4a41",
    "gfx942_conv_wgrad_aot_fp16_157a4441f476f5d0b0f9e9317d4472f458c3669a",
    "gfx942_conv_wgrad_aot_fp16_16b9ed0c5b3d33334234f4c090fd49f45c11e249",
    "gfx942_conv_wgrad_aot_fp16_1f34794800507104bcde5da6835b9e9578520f88",
    "gfx942_conv_wgrad_aot_fp16_23d1845ba29509f76df157aaaea8cca6471dc3f6",
    "gfx942_conv_wgrad_aot_fp16_272e49b84c55b684073829ec72dd60f15605d00d",
    "gfx942_conv_wgrad_aot_fp16_2a98507adf5fd9c1f543e7ab9f45f16739110e4b",
    "gfx942_conv_wgrad_aot_fp16_2af91d31f8e7410ae1589d88cf4f2eb32fbd0e3d",
    "gfx942_conv_wgrad_aot_fp16_2e4484f17c71aaf2d449671046b64b6499f1d0ac",
    "gfx942_conv_wgrad_aot_fp16_339d60b911211ff51e471c26a682eebb96f88b36",
    "gfx942_conv_wgrad_aot_fp16_37dbdcdd63e0ff2c771062f4480814b59f7b456e",
    "gfx942_conv_wgrad_aot_fp16_3ae1b421110c2825ac1bb89bb5fc6e148a049dc9",
    "gfx942_conv_wgrad_aot_fp16_3b09118301788a25dcbe0889e5943f8901435ce1",
    "gfx942_conv_wgrad_aot_fp16_3c5ea2a99d372e97e42485b33129c7d79c68ee9a",
    "gfx942_conv_wgrad_aot_fp16_3e5399b0601c45428245f51bf9a72b299e3007b8",
    "gfx942_conv_wgrad_aot_fp16_41cf3444a8c016b8796f0084134dc6c290847a3f",
    "gfx942_conv_wgrad_aot_fp16_4334d7f09db1d1e19e8f05374b6041121f40531f",
    "gfx942_conv_wgrad_aot_fp16_515d6bc84ed746092c61c3aa739406b60226a62e",
    "gfx942_conv_wgrad_aot_fp16_5d7d550426dea1cfafa9a300adf98b41aef2ced3",
    "gfx942_conv_wgrad_aot_fp16_6017b0d5b8f8f2f4d152c91d09230896fcdb5af5",
    "gfx942_conv_wgrad_aot_fp16_601c19a6f2fe198c714ca5292151774c2bdf8499",
    "gfx942_conv_wgrad_aot_fp16_719a8bbfe26c13aa62798cab3ede1ea74d23b809",
    "gfx942_conv_wgrad_aot_fp16_725bca010e08d645ca1444317ab56eb890345162",
    "gfx942_conv_wgrad_aot_fp16_7531df47679c9fa37d40dbf97dedb949934553f0",
    "gfx942_conv_wgrad_aot_fp16_7c487f2b3ded697a8f58311b61730ca61a2fe2d7",
    "gfx942_conv_wgrad_aot_fp16_8124bb0d8100264fb9bca5ec3a90ae6afd7ad685",
    "gfx942_conv_wgrad_aot_fp16_84f00dc140e308fab10f364f198b6544e1b94b3b",
    "gfx942_conv_wgrad_aot_fp16_865c68d9f7baa0551cc41b9147724a259ffa2c54",
    "gfx942_conv_wgrad_aot_fp16_86cef79be62166df4e4ef692e62f8fad7a6fa836",
    "gfx942_conv_wgrad_aot_fp16_8b1d73d8cd96452d295d6f10adc40cff9e45d926",
    "gfx942_conv_wgrad_aot_fp16_951ced2cea97c72e923e19c1038b7fccfc45f5f6",
    "gfx942_conv_wgrad_aot_fp16_96eb8b197049993738c6eb739f2decf6434498a5",
    "gfx942_conv_wgrad_aot_fp16_98f0e8a9774f1130339532bb2de031a717da8fae",
    "gfx942_conv_wgrad_aot_fp16_b3d08e11d3fd4ba3bfe18fe8d4f58ec37771bdd9",
    "gfx942_conv_wgrad_aot_fp16_b6fef3e7bd8323ff9aafdaad6ae8c829eec25165",
    "gfx942_conv_wgrad_aot_fp16_b73409e8cd690ba1a5fd535df2400d1dbc76307e",
    "gfx942_conv_wgrad_aot_fp16_b7d08726d0c256105e176650af2fa5b2e409436b",
    "gfx942_conv_wgrad_aot_fp16_b94e8c8e5a32d6844835e4550f9989f326ec84bb",
    "gfx942_conv_wgrad_aot_fp16_c1fc18a56375c03c95977dcac2c566749fb33a86",
    "gfx942_conv_wgrad_aot_fp16_ceb4e7d629fa25552fd6e373a2a6e60fe5036e85",
    "gfx942_conv_wgrad_aot_fp16_d135c9918afc1150e175ae11d16c5c69f66c7921",
    "gfx942_conv_wgrad_aot_fp16_d5328d2a5b7d94663d2d74cdb305e83e5cd83459",
    "gfx942_conv_wgrad_aot_fp16_e17fd67f7f59e4ffaadbabab262e9c490f5f8a75",
    "gfx942_conv_wgrad_aot_fp16_e5e42c94afa8b30760c4b5cbe57573c1c498570b",
    "gfx942_conv_wgrad_aot_fp16_f2dd27b939399e55ad291246fd40ada96e5c3aa4",
    "gfx942_conv_wgrad_aot_fp16_f9c1009aaa3a2581e005ba6c3844660552b390a7",
    "gfx942_conv_wgrad_aot_ncdhw_gather3d",
    "gfx942_conv_wgrad_aot_ncdhw_planes3d",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_00dc16961752b72fbd48",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_01adeb15eb493135a627",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_02643253f0d90ad32305",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_034a67f66c4119cd6041",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_04c70e359f537f3ce586",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_062bf5561219860aabac",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_07be65fb46f4fa3d1a3e",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_097587a9b78e8799e114",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_0c020d945032c676545a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_0d456cf3aa4a5a5abe4a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1011f077bc9b13529fd3",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_12a114b70b94000b4b37",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_146138b8e2ba32f59f4b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_155113f4888f70d9db59",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_169e92b1c6dfd5437e1e",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_19dfbe4dbd4d816cfa9b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1d20a685ac451befe3ce",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1dc7e8152e205653c326",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1e56e2a005e1dd9c9512",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1ef6e0b769d2fb5584b2",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1f360b40514f980fdb35",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_1f9ccd5e2d520000940f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_21538f599d714189f821",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_216740486c2f477625db",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_22761b8f0a18f0ede656",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_230a0b0c1e48d4fcb507",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_23de96195c127357d089",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_24a59b046f98d50f39f5",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_25176a8e41a23802e7ff",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_2864beff90921f5872c0",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_2a7a4a21a1fa7c002535",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_2af07bf59f3ba15a4f6c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_2c41e365d2796e5fc267",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_2ca155fbe0022b751df3",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_30924bc3b2159f810b6c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_311ccbb7e5842b84c558",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_330a4060144271929ebd",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_33e90b8a3d1f6a059fc9",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_356a1c0430f7ca2c901f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_365b97037e84775e5692",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_378cbf3bab10109c7fa3",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_37e4f10a9bad7e168a91",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_38330305ee1b1ca12847",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_3975a50438385c1c293c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_39b7d7c0ee235656d512",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_3a04e5c8c4aa1d8557db",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_3afec24a5f85945ee75d",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_3b8a43ac635312bca845",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_3c41ab9006312ec5262c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_3c56f508175a2859e48f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_42210290dbfd691974c0",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_4269a2e796e83117a964",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_48097b593317cc65e874",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_48bc3507c72cb28f3124",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_4ba7a580b2ce7d85a503",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_4bae87da74f466760b40",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_4c5f867bfdc28956bb83",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_4ca1e9d39a3da77ee1d8",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_4cc1e828f261deefdab4",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_539512b2d52031d8c5de",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_568b7e491d85936bd82b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_56ef8365a1ca7eaa48d1",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_5d4d74d7320d52fa9f28",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_5d5041e773995e5a3882",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_6053c7ae05a1f679324b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_60a9593809016009fa5e",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_60cd536e8f9bfbbfbc14",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_61ad13e4609c8491148b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_61d603d7c37d5fd123d0",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_63fce53eb8b657d59924",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_668f0dbdd2f210ac4549",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_689d2683f61942cd0534",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_6e86b0b225aa277116b7",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_71a63d9953828162f841",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_74c6d694ae9787436970",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_76623d9b4001d5925d88",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_791cb34f4c59f289fc3a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_7b1a7db2f516d7ff65e9",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_7bd9919aa7ce435d6979",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_7e70f20adebb6d6856fb",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_7f2977ac6c8a0f2ead5c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_820131302f9e98a8e41c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_835c1379fc73a0ac1967",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_8449eb4adec2c7a9e1f2",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_84d9b79904c5440aeb60",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_84f774beeea3148f460a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_8bde52a7eb5af47cbc04",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_8cd952c1f6e4f243524a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_8fd52d1e8ffa8ea08c26",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_8fd7d68c2bc05b67d1a5",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9203b0d0d39305834311",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_94ac5b779cb23a7a6bf9",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_94c0d1c5e7d3a9296254",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_99f83352e6297388c34f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9a17bd91e56f9c9bd85c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9a86772edec0a346cffb",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9b34193a202a346e7c97",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9c82622794eb8d11dc08",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9cae0ba6669e097fec0a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9d05133e09f2e7b83282",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9d0cb74cbc83f51da2c1",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9f750bde9dff85f2021f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_9f8bbcb44520ca645410",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_a4543974b0c782404a50",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_a4cf33268675e2ddec2e",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_a51c8777631fe7611d66",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_aaad8aaec7f437efcd1b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_abee6676117eb7299c1c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_adc9b32559869197f804",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_ae0988b0b4eab41d31aa",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_b42b99fe5bc5dc56842c",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_b8bc34812c33df8edf0a",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_b91d89fbd652089c6135",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_be2155f66f87217fc143",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_bee82fffadc97b693bf1",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_c1a15d8213c7a1ff218f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_c3a4db25497baf060f7b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_c3ae014514f8559b2059",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_c482f1f56d266a214ce8",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_c5d81922a70c1fbeea81",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_c773b64b480b1998b616",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_cb0a477e606b5a99371e",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_cb8027556d7fdfe7a3f4",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_d1d886f8b3ce76d750e9",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_d209bfcac638433d6bca",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_d42f7fef92d7e3ec22dd",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_d6cfd7673ba7ff88994b",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_d7fe09abb231b88d5ab1",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_d987b446b4a0b3268112",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_db16d91c77cf48ef59fc",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_db2c0ed7f1fa212c68a7",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_dc7cf180115c643404ab",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_e214b937073d25898c85",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_e24265eefe9209a63fd0",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_e41353b930b9982cb91d",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_e7efff906505c60093da",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_e82fff27be4a91f84005",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_e8b6a7f0851b81c087a9",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_ec754fccd246f2bcc602",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_ece79c97b8a6392e792f",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_ed9745e9a945aeb101eb",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_f02b8b09150edb5dcc64",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_f0c2292bce13d9a2e6de",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_f242d758bba7f74f980d",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_f48a5df77f76e0b3389e",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_f6e5e06fe87ffa5a89e8",
    "gfx942_conv_wgrad_aot_nchw_native_bf16_f77a0487060909a36753",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_05eeff76f0e0fd93bd84",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_067a4909a034f9f660dd",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0751a359fd57b593c78f",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_07ea0cd4caddc7bdb9d9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0877456549b1047c1b74",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_09a07fa050f8846729d2",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0b4a9959639ebb02d759",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0dc3fdaf2c691ceda675",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0e0d7a42a12c5b09ffc5",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0ec2d71ceb80e796b312",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_0f574705957014e27768",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_12000237bc837b97f7be",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_136ff43aeba841eb7e04",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_154ecd1e47d5e2d590e1",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_15c364204b86815c37c1",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_17071e2d6f0cd1924d8e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_179d8e9903649560577e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_17a18481b989a9da8e64",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_1a2bfef61eac66eaaec0",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_1dd6c1302309de067074",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_1ff93c8b2b3c86bf6f75",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_23e6611550d23c7cac95",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_250eaa7a1e80b8c03ef5",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_27aed289db604fbdd9ec",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_28dca15bdd0533a607fe",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_29f75c68e295dae7534e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_2a77187c4018b47f6e53",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_2ba4c041f37426759f99",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_300ac3a9b775b1d704cc",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_307d40282b68e12b9a8e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_32458c9289ccfe79f2fe",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_335f15009082f2fb4899",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_348fe99e0658cb84ff17",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_357cb365dc7bdde989a7",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_3661585dfab7950e964e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_36a601b93143db517015",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_3ce54890d023d8f90aca",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_3cf0fddfb9defd2aca31",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_3eaff232c4b6aa6b0b8a",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_410bbbc8e3c2c855d827",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_41a82a4d4a40b9068007",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_4326e00c092022128edc",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_4328f08dbece28d503a3",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_479fef2b10eb41fa3457",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_4cee556f51e0ae220ceb",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_4d625d45d5d4bc880050",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_4e1ead83b75e65c03de7",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_4ff2eaec684f890ad68d",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_50ad31f1aab09eabf619",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_5125e405ae15196c0fec",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_5283affceedb71517fda",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_53cf0bffe734a026a5b1",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_5572fe5aad6d0de6cc53",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_585061ee29494e5045e5",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_586ac90ff384e85d6ced",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_5bc70986b8fd44620edc",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_6398da387ded1cc672de",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_63f2211c0c4d12409e39",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_66a67b9cc79e7cc1012c",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_670c7220a58f375c1c31",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_67a4b85ff390d58d1694",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_69fac977a576e9801493",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_6a72a0f199e70854f999",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_6d2cfaf2afb3ae529b31",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_6e2061e2d6497e014b41",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_6efd314149d16827035f",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7140938391f0b960156e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_724c404747d77f431ec6",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_74349c5aa67e504afaa2",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_745af3e77bf6b09745d9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_74f6c1a2521a26a27e95",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_794cd4cbd7cd20d3759d",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7a5c50c056b0168536bc",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7c18327cfa58618ffb59",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7ce7106b05709ba56722",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7d1e19ccaae4d08461d4",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7d1fe831afdb15ab1ac9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_7f6fc3e1ddb6ea89c525",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_858a31b701a05aaa90b4",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_87587f7c817ddf050b8f",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_896d6c2d53e102f04493",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_8aee8e2852923383f855",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_8bbc18053afaff31ce55",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_9113cb95a583f8717e25",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_931b4b724bfbab1487c0",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_931f75ec5fc9721f6a12",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_9320078e8350d75db025",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_9453622ff38b6c744da5",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_965f7fe4cb9e0e81d7d2",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_966b17558024a5ffc9a1",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_970f02c89721865d44d1",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_984f16abcac968336b17",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_98869c791cbd8c4e2ad8",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_9a0409e8b4dda0cd8f2c",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_9f5b8aed0cada45d7388",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_a089e28a1017b329b37e",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_a2ab833313377173eb60",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_a33b41cbc98511d06fef",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_a7e9bdf95851250087bf",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_ada3a95365ea500acfbf",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_aed53965b20b3b7cbc1d",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_b0b4695a0ba91f39aa52",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_b2fb5bbd0a2d493490c7",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_b6567d714df1fa80fb0d",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_b68708b5418ddccc77ed",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_b7ac8467dfa3927975d4",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_b8db6ff29400439fdec4",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_bd3d4d2792459132e5ed",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_bdf20885b6f4de51d5ef",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_be2fcf10410d7ab6c372",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_c455b9ab51858efb43b9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_c4653e8869482cade6c9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_c63ce0aac11f2de6f3ca",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_c7d5a9416d1d0ef46f81",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_c7ebf88506156a6605f0",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_ca288842e430dc5eca1b",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_cade32b3d4f6c63686f9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_cb7883b933e3a2b23251",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_cd98d1c6401fa9908047",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_cec4ce6ef6cd217498b8",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_d1d79056e4049333d023",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_d3d85b923943ce4d125d",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_d4ae5e9061523e616a4f",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_d65499d3062ea3b79650",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_d71b8eca06ead27ee1e9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_dd86ff5f4cac12328523",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_dd9b232bf380a6152ffa",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e0e0f94fcac10006b7fe",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e14b1bbf13888d6245b6",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e53860b425dd7cb025e7",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e581f92cf7e586627520",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e706e7805cf32f0f54db",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e8c754dd6d85f6cf114c",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e9bab55211c7decbca73",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_e9fe3a174ee01512c914",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_eb2d6cff6a66110edd47",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_eb9ff9449d057aa89394",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_ec378158657eecd659fb",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_ec61e60e8bfed3926855",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f23183da13896f2b1f96",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f2d9dd9a594899beceb3",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f6940b622bb210db673a",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f7d5be6b8d7b08e91462",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f8988fc944653ab89731",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f94fff66df65eec45bf9",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_f9e4860f650b96eba53a",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_fa29f80c1040f0a35557",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_fdd9d060d5f8df272898",
    "gfx942_conv_wgrad_aot_nchw_native_fp16_fee431d2040a9974da5a",
    "gfx942_conv_wgrad_aot_nchw_prep",
    "gfx942_conv_wgrad_aot_nchw_tail",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_cols_v1",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_cols_v2",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_cols_v4",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_cols_v8",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_rows_v1",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_rows_v2",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_rows_v4",
    "gfx942_conv_wgrad_aot_nchw_transpose_narrow_rows_v8",
    "gfx942_conv_wgrad_aot_nchw_transpose_u8",
    "gfx942_conv_wgrad_aot_nchw_transpose_u8_tall",
    "gfx942_conv_wgrad_aot_nchw_transpose_v1",
    "gfx942_conv_wgrad_aot_nchw_transpose_v2",
    "gfx942_conv_wgrad_aot_nchw_transpose_v4",
    "gfx942_conv_wgrad_aot_nchw_transpose_v8",
    "gfx942_conv_wgrad_aot_wsreduce_bf16_28b031896caeb6def3154334d369f705d50d4565",
    "gfx942_conv_wgrad_aot_wsreduce_bf16_6152dbc9fae84c0eedfc408d81ca7113e58b0342",
    "gfx942_conv_wgrad_aot_wsreduce_fp16_88e3913611a6c5d5b68f65f71a2fe7bfe26c529d",
};
// clang-format on

template <std::size_t N>
std::set<std::string> nameSet(const std::array<const char*, N>& names)
{
    return std::set<std::string>(names.begin(), names.end());
}

/// The emitted inventory, keyed by architecture.
const std::map<std::string, ExpectedInventory>& expectedByArch()
{
    static const std::map<std::string, ExpectedInventory> s_expected = {
        {"gfx942", ExpectedInventory{nameSet(ARCH0_PACK_NAMES), nameSet(ARCH0_KERNEL_NAMES)}},
    };
    return s_expected;
}

/// The runtime source kind every kernel must declare at the loader. A packaged bundle
/// is lowered to a kpack archive first, so the authored builder kind is not what
/// arrives.
constexpr ingestor::KernelSourceKind EXPECTED_SOURCE_KIND = ingestor::KernelSourceKind::KPACK;

class TestGfx942ConvWgradAotPacks : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
        ASSERT_FALSE(_arch.empty())
            << "HIPDNN_TEST_EXPECTED_ARCH is unset, so this census has no expectation to "
               "check against. The architecture is supplied explicitly by the caller; it "
               "is never detected from a device and never taken from the descriptors "
               "being censused.";

        const auto& table = expectedByArch();
        auto row = table.find(_arch);
        if(row == table.end())
        {
            row = table.find(ARCH_WILDCARD);
        }
        ASSERT_NE(row, table.end())
            << "this bundle emitted no descriptors for architecture '" << _arch
            << "' and no architecture-independent ones either, so there is no expected "
               "identity to check. Either the wrong architecture was requested or the "
               "generation that produced this bundle did not cover it.";
        _expected = &row->second;

        const auto& sets = discoverDescriptorSets();
        const auto match = std::find_if(sets.begin(), sets.end(), [](const auto& set) {
            return set.engine.name == "hipkernel:Gfx942ConvWgradAot";
        });
        ASSERT_NE(match, sets.end())
            << "descriptor set 'hipkernel:Gfx942ConvWgradAot' did not load. Either its "
               "descriptors were never installed under the tree this binary reads, or "
               "its pack failed to register its native symbols and every descriptor "
               "naming one of them was dropped.";
        _set = &*match;
    }

    std::string _arch;
    const ExpectedInventory* _expected = nullptr;
    const ingestor::DescriptorSet* _set = nullptr;
};

TEST_F(TestGfx942ConvWgradAotPacks, LoadsExactlyTheEmittedPacks)
{
    std::set<std::string> loaded;
    for(const auto& pack : _set->packs)
    {
        loaded.insert(pack.name);
    }
    // Set equality, not a count: a missing pack and an extra one cancel in a count.
    EXPECT_EQ(loaded, _expected->packNames);
}

TEST_F(TestGfx942ConvWgradAotPacks, LoadsExactlyTheEmittedKernels)
{
    std::set<std::string> loaded;
    for(const auto& pack : _set->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            loaded.insert(kernel.name);
        }
    }
    EXPECT_EQ(loaded, _expected->kernelNames);
}

TEST_F(TestGfx942ConvWgradAotPacks, EveryLoadedDescriptorCoversTheRequestedArch)
{
    for(const auto& pack : _set->packs)
    {
        EXPECT_TRUE(ingestor::archSupports(pack.arch, _arch))
            << "pack '" << pack.name << "' does not cover '" << _arch
            << "', so this is not that architecture's shard";
        for(const auto& kernel : pack.kernels)
        {
            EXPECT_TRUE(ingestor::archSupports(kernel.arch, _arch))
                << "kernel '" << kernel.name << "' does not cover '" << _arch << "'";
        }
    }
}

TEST_F(TestGfx942ConvWgradAotPacks, EveryKernelDeclaresTheEmittedRuntimeSourceKind)
{
    for(const auto& pack : _set->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            // A multi-launch kernel (the native-NCHW split-C pack) keeps a default `source`;
            // the kinds it ships are its `sources` entries'.
            if(!kernel.sources.empty())
            {
                for(const auto& [launch, source] : kernel.sources)
                {
                    EXPECT_EQ(source.kind, EXPECTED_SOURCE_KIND)
                        << "kernel '" << kernel.name << "' launch '" << launch
                        << "' reached the loader as a different source kind than this "
                        << "bundle ships";
                }
                continue;
            }
            EXPECT_EQ(kernel.source.kind, EXPECTED_SOURCE_KIND)
                << "kernel '" << kernel.name << "' reached the loader as a different "
                << "source kind than this bundle ships";
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
