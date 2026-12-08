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
 * @file TestRockeLayernormBwdPacks.cpp
 * @brief A census of what hipkernel:RockeLayernormBwd actually loads, read through
 *        hip_kernel_provider::kernel_ingestor_engine::discoverDescriptorSets(), which runs the
 *        provider's real typed registration before validating and loading, so a pack whose
 *        native symbols do not register drops out here rather than at first dispatch on a
 *        device. The engine is slotted (RFC 0021): its packs live under the slots they serve,
 *        `dx` (single-launch kernels) and `dwdb` (kernels launching `dwdb` and `dwdb_reduce`).
 *
 * The expectations are read from this engine's own authored KDPs,
 * descriptors/rocKE/rocke_layernorm_bwd/artifacts/rocke_layernorm_bwd_{dx,dwdb}_gfx950.kdp.json
 * (dx: 120 = dtype x stats dtype x block_size x vec x fast_reduce; dwdb: 240 = dtype x stats
 * dtype x block_size x vec x unroll), not hand-maintained separately -- regenerate these lists
 * from those files if the catalog changes.
 *
 * This file belongs to the census binary, hip_kernel_provider_census_tests, not the ordinary
 * unit binary: every case below needs a descriptor shard and the census environment. The
 * matcher/dispatch tests are in TestRockeLayernormBwdEngine.cpp instead.
 *
 * Register one entry with hkp_register_census_tests() in src/tests/CMakeLists.txt, gated on
 * hkp_rocke_layernorm_bwd_available() (descriptor-packaging/cmake/HkpPackaging.cmake).
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

constexpr const char* ENGINE_NAME = "hipkernel:RockeLayernormBwd";
constexpr const char* DX_PACK_NAME = "hipkernel:rocke_layernorm_bwd_dx_gfx950";
constexpr const char* DWDB_PACK_NAME = "hipkernel:rocke_layernorm_bwd_dwdb_gfx950";

// clang-format off
constexpr std::array<const char*, 120> EXPECTED_DX_KERNEL_NAMES = {
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v2",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v2_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v2_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v4",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v4_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v4_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v8",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v8_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v8_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b1024_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v2",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v2_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v2_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v4",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v4_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v4_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v8",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v8_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v8_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b128_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v2",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v2_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v2_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v4",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v4_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v4_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v8",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v8_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v8_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b256_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v2",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v2_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v2_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v4",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v4_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v4_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v8",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v8_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v8_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b512_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v2",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v2_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v2_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v4",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v4_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v4_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v8",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v8_fr",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v8_sf32",
    "rocke_layernorm2d_bwd_dx_bf16_b64_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v2",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v2_fr",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v2_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v4",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v4_fr",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v4_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v8",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v8_fr",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v8_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b1024_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b128_v2",
    "rocke_layernorm2d_bwd_dx_f16_b128_v2_fr",
    "rocke_layernorm2d_bwd_dx_f16_b128_v2_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b128_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b128_v4",
    "rocke_layernorm2d_bwd_dx_f16_b128_v4_fr",
    "rocke_layernorm2d_bwd_dx_f16_b128_v4_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b128_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b128_v8",
    "rocke_layernorm2d_bwd_dx_f16_b128_v8_fr",
    "rocke_layernorm2d_bwd_dx_f16_b128_v8_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b128_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b256_v2",
    "rocke_layernorm2d_bwd_dx_f16_b256_v2_fr",
    "rocke_layernorm2d_bwd_dx_f16_b256_v2_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b256_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b256_v4",
    "rocke_layernorm2d_bwd_dx_f16_b256_v4_fr",
    "rocke_layernorm2d_bwd_dx_f16_b256_v4_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b256_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b256_v8",
    "rocke_layernorm2d_bwd_dx_f16_b256_v8_fr",
    "rocke_layernorm2d_bwd_dx_f16_b256_v8_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b256_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b512_v2",
    "rocke_layernorm2d_bwd_dx_f16_b512_v2_fr",
    "rocke_layernorm2d_bwd_dx_f16_b512_v2_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b512_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b512_v4",
    "rocke_layernorm2d_bwd_dx_f16_b512_v4_fr",
    "rocke_layernorm2d_bwd_dx_f16_b512_v4_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b512_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b512_v8",
    "rocke_layernorm2d_bwd_dx_f16_b512_v8_fr",
    "rocke_layernorm2d_bwd_dx_f16_b512_v8_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b512_v8_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b64_v2",
    "rocke_layernorm2d_bwd_dx_f16_b64_v2_fr",
    "rocke_layernorm2d_bwd_dx_f16_b64_v2_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b64_v2_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b64_v4",
    "rocke_layernorm2d_bwd_dx_f16_b64_v4_fr",
    "rocke_layernorm2d_bwd_dx_f16_b64_v4_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b64_v4_sf32_fr",
    "rocke_layernorm2d_bwd_dx_f16_b64_v8",
    "rocke_layernorm2d_bwd_dx_f16_b64_v8_fr",
    "rocke_layernorm2d_bwd_dx_f16_b64_v8_sf32",
    "rocke_layernorm2d_bwd_dx_f16_b64_v8_sf32_fr",
};

constexpr std::array<const char*, 240> EXPECTED_DWDB_KERNEL_NAMES = {
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b1024_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b128_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b256_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b512_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_bf16_b64_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b1024_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b128_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b256_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b512_v8_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v2_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v4_u8_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u1",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u1_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u2",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u2_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u4",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u4_sf32",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u8",
    "rocke_layernorm2d_bwd_dwdb_f16_b64_v8_u8_sf32",
};
// clang-format on

class TestRockeLayernormBwdPacks : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
        ASSERT_FALSE(_arch.empty())
            << "HIPDNN_TEST_EXPECTED_ARCH is unset, so this census has no expectation to "
               "check against.";
        ASSERT_EQ(_arch, "gfx950")
            << "this engine's KDPs ship gfx950 only; a request for another architecture has "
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

    const ingestor::SlotDescriptorSet& slot(const char* name) const
    {
        const auto found = std::find_if(
            _set->slots.begin(), _set->slots.end(), [&](const auto& s) { return s.name == name; });
        EXPECT_NE(found, _set->slots.end()) << "slot '" << name << "' did not load";
        static const ingestor::SlotDescriptorSet EMPTY;
        return found == _set->slots.end() ? EMPTY : *found;
    }

    static std::set<std::string> kernelNames(const ingestor::SlotDescriptorSet& slot)
    {
        std::set<std::string> names;
        for(const auto& pack : slot.packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                names.insert(kernel.name);
            }
        }
        return names;
    }

    static size_t kernelCount(const ingestor::SlotDescriptorSet& slot)
    {
        size_t count = 0;
        for(const auto& pack : slot.packs)
        {
            count += pack.kernels.size();
        }
        return count;
    }

    std::string _arch;
    const ingestor::DescriptorSet* _set = nullptr;
};

TEST_F(TestRockeLayernormBwdPacks, DeclaresTheDxAndDwdbSlotsInLaunchOrder)
{
    ASSERT_EQ(_set->slots.size(), 2U);
    EXPECT_EQ(_set->slots[0].name, "dx");
    EXPECT_EQ(_set->slots[1].name, "dwdb");
    // The engine keeps no selection state of its own: every pack sits under a slot.
    EXPECT_TRUE(_set->packs.empty());
}

TEST_F(TestRockeLayernormBwdPacks, EachSlotLoadsExactlyItsOnePack)
{
    const auto packNames = [](const ingestor::SlotDescriptorSet& s) {
        std::set<std::string> names;
        for(const auto& pack : s.packs)
        {
            names.insert(pack.name);
            EXPECT_EQ(pack.slot, s.name);
        }
        return names;
    };
    EXPECT_EQ(packNames(slot("dx")), std::set<std::string>{DX_PACK_NAME});
    EXPECT_EQ(packNames(slot("dwdb")), std::set<std::string>{DWDB_PACK_NAME});
}

TEST_F(TestRockeLayernormBwdPacks, LoadsExactlyTheAuthoredKernels)
{
    // Set equality, not a count: a missing kernel and an extra one cancel in a count.
    EXPECT_EQ(
        kernelNames(slot("dx")),
        std::set<std::string>(EXPECTED_DX_KERNEL_NAMES.begin(), EXPECTED_DX_KERNEL_NAMES.end()));
    EXPECT_EQ(kernelNames(slot("dwdb")),
              std::set<std::string>(EXPECTED_DWDB_KERNEL_NAMES.begin(),
                                    EXPECTED_DWDB_KERNEL_NAMES.end()));
}

TEST_F(TestRockeLayernormBwdPacks, LoadsExactly120DxAnd240DwdbKernels)
{
    EXPECT_EQ(kernelCount(slot("dx")), 120U);
    EXPECT_EQ(kernelCount(slot("dwdb")), 240U);
}

TEST_F(TestRockeLayernormBwdPacks, EveryLoadedDescriptorCoversTheRequestedArch)
{
    for(const auto& s : _set->slots)
    {
        for(const auto& pack : s.packs)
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
}

/// A packaged bundle is lowered to a kpack archive, so the authored `kind: "rocke"` is not what
/// arrives at the loader -- for the single launch of a dx kernel and for each launch of a dwdb
/// kernel alike.
TEST_F(TestRockeLayernormBwdPacks, EveryLaunchDeclaresTheKpackRuntimeSourceKind)
{
    for(const auto& s : _set->slots)
    {
        for(const auto& pack : s.packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                if(kernel.sources.empty())
                {
                    EXPECT_EQ(kernel.source.kind, ingestor::KernelSourceKind::KPACK) << kernel.name;
                    continue;
                }
                for(const auto& [launch, source] : kernel.sources)
                {
                    EXPECT_EQ(source.kind, ingestor::KernelSourceKind::KPACK)
                        << kernel.name << " launch " << launch;
                }
            }
        }
    }
}

TEST_F(TestRockeLayernormBwdPacks, DxKernelsAreSingleLaunchAndDwdbKernelsCarryTheirTwoLaunches)
{
    for(const auto& pack : slot("dx").packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            EXPECT_TRUE(kernel.sources.empty()) << kernel.name;
        }
    }
    for(const auto& pack : slot("dwdb").packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            std::set<std::string> launches;
            for(const auto& entry : kernel.sources)
            {
                launches.insert(entry.first);
            }
            EXPECT_EQ(launches, (std::set<std::string>{"dwdb", "dwdb_reduce"})) << kernel.name;
        }
    }
}

TEST_F(TestRockeLayernormBwdPacks, DeclaresTheConfiguredSdkVersion)
{
    EXPECT_EQ(_set->engine.sdkVersion, hipdnn_data_sdk::utilities::Version{std::string("1.0.0")});
}

TEST_F(TestRockeLayernormBwdPacks, ExposesEachSlotsConfiguredKnobs)
{
    const auto knobsOf = [&](const char* name) {
        const auto found = std::find_if(_set->engine.slots.begin(),
                                        _set->engine.slots.end(),
                                        [&](const auto& s) { return s.name == name; });
        EXPECT_NE(found, _set->engine.slots.end());
        return found == _set->engine.slots.end() ? std::vector<std::string>{} : found->knobs;
    };
    EXPECT_EQ(knobsOf("dx"), (std::vector<std::string>{"block_threads", "vec", "fast_reduce"}));
    EXPECT_EQ(knobsOf("dwdb"), (std::vector<std::string>{"block_threads", "vec", "unroll"}));
}

/// One engine-level graph matcher admits the node type and validates shapes, so no pack carries
/// a graph-scoped criterion; each slot has its own kernel-scoped matcher and dispatch.
TEST_F(TestRockeLayernormBwdPacks, CarriesNoGraphScopedMatcherAndOneKernelMatcherPerSlot)
{
    EXPECT_FALSE(_set->engine.graphMatchNativeSymbol.empty());
    const auto count = [&](ingestor::MatchScope scope) {
        return std::count_if(_set->matchers.begin(), _set->matchers.end(), [&](const auto& m) {
            return m.scope == scope;
        });
    };
    EXPECT_EQ(count(ingestor::MatchScope::GRAPH), 0);
    EXPECT_EQ(count(ingestor::MatchScope::KERNEL), 2);
}

TEST_F(TestRockeLayernormBwdPacks, EachSlotHasItsOwnDispatch)
{
    std::set<std::string> symbols;
    for(const auto& dispatch : _set->dispatches)
    {
        symbols.insert(dispatch.dispatchSymbol);
    }
    EXPECT_EQ(symbols,
              (std::set<std::string>{"hipkernel.rocke_layernorm_bwd.dx.dispatch",
                                     "hipkernel.rocke_layernorm_bwd.dwdb.dispatch"}));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
