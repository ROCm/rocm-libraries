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
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file TestRockeLayernormFwdTrainingPacks.cpp
 * @brief A census of what hipkernel:RockeLayernormFwdTraining actually loads, read through
 *        hip_kernel_provider::kernel_ingestor_engine::discoverDescriptorSets(), which runs the
 *        provider's real typed registration before validating and loading, so a pack whose
 *        native symbols do not register drops out here rather than at first dispatch on a
 *        device. Mirrors TestGfx950ConvFwdAotPacks.cpp's structure for the other rocke-kind
 *        pack family.
 *
 * The expectations are read from this engine's own authored KDP,
 * descriptors/rocKE/rocke_layernorm_fwd_training/artifacts/rocke_layernorm_fwd_training_gfx950.kdp.json
 * (240 instances: dtype x stats dtype x block_size x vec x fast_reduce x cheap_reduce, plan §3.2), not
 * hand-maintained separately -- regenerate this list from that file if the catalog changes.
 *
 * This file belongs to the census binary, hip_kernel_provider_census_tests, not the ordinary
 * unit binary: every case below needs a descriptor shard and the census environment. The
 * generated matcher/dispatch tests are in TestRockeLayernormFwdTrainingEngine.cpp instead.
 *
 * Register one entry with hkp_register_census_tests() in src/tests/CMakeLists.txt, gated on
 * hkp_rocke_layernorm_fwd_training_available() (descriptor-packaging/cmake/HkpPackaging.cmake).
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

constexpr const char* ENGINE_NAME = "hipkernel:RockeLayernormFwdTraining";
constexpr const char* PACK_NAME = "hipkernel:rocke_layernorm_fwd_training_gfx950";

// clang-format off
constexpr std::array<const char*, 240> EXPECTED_KERNEL_NAMES = {
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N1024_b128_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N1024_b256_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N1024_b512_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N128_b64_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N2048_b1024_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N2048_b256_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N2048_b512_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N256_b128_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N256_b64_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N4096_b1024_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N4096_b512_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N512_b128_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N512_b256_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N512_b64_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_dyn",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_bf16_N8192_b1024_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N1024_b128_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N1024_b256_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N1024_b512_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N128_b64_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N2048_b1024_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N2048_b256_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N2048_b512_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N256_b128_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N256_b64_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N4096_b1024_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N4096_b512_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N512_b128_v4_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N512_b256_v2_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N512_b64_v8_smv_sf32_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_dyn",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_dyn_fr_cr",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_sf32_dyn",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_sf32_dyn_cr",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_sf32_dyn_fr",
    "rocke_layernorm2d_fwd_f16_N8192_b1024_v8_smv_sf32_dyn_fr_cr",
};
// clang-format on

class TestRockeLayernormFwdTrainingPacks : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
        ASSERT_FALSE(_arch.empty())
            << "HIPDNN_TEST_EXPECTED_ARCH is unset, so this census has no expectation to "
               "check against.";
        ASSERT_EQ(_arch, "gfx950")
            << "this engine's KDP ships gfx950 only; a request for another architecture has "
               "no expected identity to check here.";

        const auto& sets = discoverDescriptorSets();
        const auto match = std::find_if(sets.begin(), sets.end(), [](const auto& set) {
            return set.engine.name == ENGINE_NAME;
        });
        ASSERT_NE(match, sets.end())
            << "descriptor set '" << ENGINE_NAME
            << "' did not load. Either its descriptors "
               "were never installed under the tree this binary reads, or its pack failed to "
               "register its native symbols and every descriptor naming one of them was "
               "dropped.";
        _set = &*match;
    }

    std::string _arch;
    const ingestor::DescriptorSet* _set = nullptr;
};

TEST_F(TestRockeLayernormFwdTrainingPacks, LoadsExactlyOnePack)
{
    std::set<std::string> loaded;
    for(const auto& pack : _set->packs)
    {
        loaded.insert(pack.name);
    }
    EXPECT_EQ(loaded, std::set<std::string>{PACK_NAME});
}

TEST_F(TestRockeLayernormFwdTrainingPacks, LoadsExactlyTheAuthoredKernels)
{
    std::set<std::string> loaded;
    for(const auto& pack : _set->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            loaded.insert(kernel.name);
        }
    }
    const std::set<std::string> expected(EXPECTED_KERNEL_NAMES.begin(),
                                         EXPECTED_KERNEL_NAMES.end());
    // Set equality, not a count: a missing kernel and an extra one cancel in a count.
    EXPECT_EQ(loaded, expected);
}

TEST_F(TestRockeLayernormFwdTrainingPacks, LoadsExactly240Kernels)
{
    size_t count = 0;
    for(const auto& pack : _set->packs)
    {
        count += pack.kernels.size();
    }
    EXPECT_EQ(count, 240U);
}

TEST_F(TestRockeLayernormFwdTrainingPacks, EveryLoadedDescriptorCoversTheRequestedArch)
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

/// A packaged bundle is lowered to a kpack archive, so the authored `kind: "rocke"` is not
/// what arrives at the loader.
TEST_F(TestRockeLayernormFwdTrainingPacks, EveryKernelDeclaresTheKpackRuntimeSourceKind)
{
    for(const auto& pack : _set->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            EXPECT_EQ(kernel.source.kind, ingestor::KernelSourceKind::KPACK)
                << "kernel '" << kernel.name << "' reached the loader as a different source "
                << "kind than this bundle ships";
        }
    }
}

TEST_F(TestRockeLayernormFwdTrainingPacks, DeclaresTheConfiguredSdkVersion)
{
    EXPECT_EQ(_set->engine.sdkVersion, hipdnn_data_sdk::utilities::Version{std::string("1.0.0")});
}

TEST_F(TestRockeLayernormFwdTrainingPacks, ExposesTheConfiguredKnobs)
{
    for(const char* knob : {"block_threads", "vec", "fast_reduce", "cheap_reduce"})
    {
        EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), knob),
                  _set->engine.knobs.end())
            << "knob '" << knob << "' is missing from the engine's declared knob list";
    }
}

/// This engine ranks by its descriptors' own `priority` (a deterministic tie-break; no
/// trained model ships yet); its UHD sort_kernel_catalog symbol must still be REGISTERED, or every candidate would tie and dispatch would fall back to
/// authoring order.
TEST_F(TestRockeLayernormFwdTrainingPacks, RanksThroughItsRegisteredScoreSymbol)
{
    ASSERT_TRUE(_set->heuristic.has_value());
    EXPECT_EQ(_set->heuristic->nativeSymbol, "hipkernel.rocke_layernorm_fwd_training.score");
    EXPECT_TRUE(
        ingestor::ScoreRegistry::isRegistered("hipkernel.rocke_layernorm_fwd_training.score"));
}

/// Single-pack engine: its own graph_match admits the node type and validates shape, so it
/// carries no graph-scoped criterion. Mirrors TestGfx950ConvFwdAotPacks.cpp's
/// CarriesNoGraphScopedMatcher.
TEST_F(TestRockeLayernormFwdTrainingPacks, CarriesNoGraphScopedMatcher)
{
    EXPECT_FALSE(_set->engine.graphMatchNativeSymbol.empty());
    const auto graphScoped
        = std::count_if(_set->matchers.begin(), _set->matchers.end(), [](const auto& matcher) {
              return matcher.scope == ingestor::MatchScope::GRAPH;
          });
    EXPECT_EQ(graphScoped, 0);
}

TEST_F(TestRockeLayernormFwdTrainingPacks, CarriesExactlyOneSharedKernelScopedMatcher)
{
    const auto kernelScoped
        = std::count_if(_set->matchers.begin(), _set->matchers.end(), [](const auto& matcher) {
              return matcher.scope == ingestor::MatchScope::KERNEL;
          });
    EXPECT_EQ(kernelScoped, 1);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
