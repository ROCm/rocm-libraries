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
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file TestGfx950ConvWgradAotPacks.cpp
 * @brief A census of what hipkernel:Gfx950ConvWgradAot actually loads, read through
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
 *
 * Laid out as IngestorGenerator emits it for the sibling conv AOT engines; the inventory is
 * rendered from this bundle's KDPs. The engine ranks with a trained UHD bound in its UED;
 * its registered score symbol (planScore) is the fallback when that model does not load.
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

// "gfx950"
constexpr std::array<const char*, 27> ARCH0_PACK_NAMES = {
    "hipkernel:gfx950_conv_wgrad_aot_bf16_direct",
    "hipkernel:gfx950_conv_wgrad_aot_bf16_implicit",
    "hipkernel:gfx950_conv_wgrad_aot_bf16_implicit_wsst",
    "hipkernel:gfx950_conv_wgrad_aot_c2b_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_c2b_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_fp16_direct",
    "hipkernel:gfx950_conv_wgrad_aot_fp16_implicit",
    "hipkernel:gfx950_conv_wgrad_aot_fp16_implicit_wsst",
    "hipkernel:gfx950_conv_wgrad_aot_fx_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_fx_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ig_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_ig_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_fold_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_fold_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_pwfts_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_pwfts_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_pwts_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_pwts_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_stemts_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_stemts_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_ts_bf16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_native_ts_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_prep",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_tail",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_transpose",
};
constexpr std::array<const char*, 415> ARCH0_KERNEL_NAMES = {
    "gfx950_conv_wgrad_aot_bf16_0b8bffeb916cbfe0b4798d1ac08b0d925ae31ca4",
    "gfx950_conv_wgrad_aot_bf16_0d4d78892549c572122e8c036073cd6efb113888",
    "gfx950_conv_wgrad_aot_bf16_11cda9c238091592082b89d2a375f561a1ed752f",
    "gfx950_conv_wgrad_aot_bf16_146e6469f9d54a2c28e6883770f164a567f9b8c7",
    "gfx950_conv_wgrad_aot_bf16_19f009a684a2070f0991045254ced32c394e9e87",
    "gfx950_conv_wgrad_aot_bf16_1cda2172a6c070d6e8e2587091e1cc42935c02ce",
    "gfx950_conv_wgrad_aot_bf16_1d862ee3ebe4521c688820399cd934c63a3cfcc5",
    "gfx950_conv_wgrad_aot_bf16_280bf82b79b9bf23b0eff6e4197d2674ecb5e30a",
    "gfx950_conv_wgrad_aot_bf16_293d7eb9fe9a99da74f80d1c26d11d2bd2e59dee",
    "gfx950_conv_wgrad_aot_bf16_2bb3fe75c8dba1b6c9f782cac766a147537c5c8b",
    "gfx950_conv_wgrad_aot_bf16_302f7ad63161f25d13a6726dd8b7af9476815ed6",
    "gfx950_conv_wgrad_aot_bf16_311566be4ab5164b876fd9fed29b8308d6c6b921",
    "gfx950_conv_wgrad_aot_bf16_437366bd5db6a65efcaaf400ba4eee66090a35ea",
    "gfx950_conv_wgrad_aot_bf16_4c5bee183306286d53b2deca452ea43bd776ef45",
    "gfx950_conv_wgrad_aot_bf16_549fb6d5e278dd08c2c3a83a902ec3c2fc3dd9ba",
    "gfx950_conv_wgrad_aot_bf16_5adae96a865695d4b54eda3881335353e1e206b7",
    "gfx950_conv_wgrad_aot_bf16_5f0466d8b8d07f8ea2c05518a0c082e98f92f911",
    "gfx950_conv_wgrad_aot_bf16_70b482e705413e720aab46eca9f2c3551a5a6469",
    "gfx950_conv_wgrad_aot_bf16_714eda71777d9cfbd673be1b9a3354b998d1a504",
    "gfx950_conv_wgrad_aot_bf16_72d26a19fe3b2e5de115091cb36d04ac0d88771c",
    "gfx950_conv_wgrad_aot_bf16_8818834f801d0a03b12afe823260fc77ec834704",
    "gfx950_conv_wgrad_aot_bf16_8819e91cc5ee565e48d3f08eda0eb233450e75f1",
    "gfx950_conv_wgrad_aot_bf16_88d0ed8da7c8f8a2df463f5b879d9d1b536ca78d",
    "gfx950_conv_wgrad_aot_bf16_8abef61e496765699c07c8fecf499ac5bbeece06",
    "gfx950_conv_wgrad_aot_bf16_96788e2b749bb51ddf95a478450547906fc8b499",
    "gfx950_conv_wgrad_aot_bf16_a2458f6a1139c83ad46afb551d342ecaa7199a19",
    "gfx950_conv_wgrad_aot_bf16_acb716b4bd82cda2c777388b71a0594eead05adc",
    "gfx950_conv_wgrad_aot_bf16_b8f929a56f06281cbefda534b179dc978cbcbff3",
    "gfx950_conv_wgrad_aot_bf16_b99187841aa0eb668f3d5ad5cafa727ec33ab950",
    "gfx950_conv_wgrad_aot_bf16_c05fcdcce1fafcb3acf7ded9ba86c62739cc9c1f",
    "gfx950_conv_wgrad_aot_bf16_c2b_100ffca52cc85eb6aa7b",
    "gfx950_conv_wgrad_aot_bf16_c2b_14aa6d6aef7b5bd7a42f",
    "gfx950_conv_wgrad_aot_bf16_c2b_232fb04a87af5e998802",
    "gfx950_conv_wgrad_aot_bf16_c2b_2994dab4d30953eabf6c",
    "gfx950_conv_wgrad_aot_bf16_c2b_47394bf0fa9058799565",
    "gfx950_conv_wgrad_aot_bf16_c2b_4851295c006c51b19370",
    "gfx950_conv_wgrad_aot_bf16_c2b_49afa214fe8552238df8",
    "gfx950_conv_wgrad_aot_bf16_c2b_4d8f2ea14ef65d15a5bd",
    "gfx950_conv_wgrad_aot_bf16_c2b_4ff04fe04d5c5fe18a9c",
    "gfx950_conv_wgrad_aot_bf16_c2b_565df7cace995c4f8665",
    "gfx950_conv_wgrad_aot_bf16_c2b_5bf11db59db05114ae77",
    "gfx950_conv_wgrad_aot_bf16_c2b_5f595440241e564abab2",
    "gfx950_conv_wgrad_aot_bf16_c2b_6390a73843355e7184a1",
    "gfx950_conv_wgrad_aot_bf16_c2b_6d324ffa6c6e504b98a3",
    "gfx950_conv_wgrad_aot_bf16_c2b_702d7fb75ac35dea88a8",
    "gfx950_conv_wgrad_aot_bf16_c2b_7068cc11e8855f709df3",
    "gfx950_conv_wgrad_aot_bf16_c2b_76a4ed597afa55d99e2d",
    "gfx950_conv_wgrad_aot_bf16_c2b_7769f3edc9fd518d91bd",
    "gfx950_conv_wgrad_aot_bf16_c2b_792ace9f30f05c0a881b",
    "gfx950_conv_wgrad_aot_bf16_c2b_7bd383f012675202980d",
    "gfx950_conv_wgrad_aot_bf16_c2b_8213db97de3c5705974c",
    "gfx950_conv_wgrad_aot_bf16_c2b_83278cb5b8ae557baeed",
    "gfx950_conv_wgrad_aot_bf16_c2b_855e825f34f552b2a3f9",
    "gfx950_conv_wgrad_aot_bf16_c2b_8b5f3db64b6e5273a1dc",
    "gfx950_conv_wgrad_aot_bf16_c2b_8eaae428c09f51da8e86",
    "gfx950_conv_wgrad_aot_bf16_c2b_95baf76647e65798b93a",
    "gfx950_conv_wgrad_aot_bf16_c2b_97b2213e128d515c9c9c",
    "gfx950_conv_wgrad_aot_bf16_c2b_9963ae95e923514aab70",
    "gfx950_conv_wgrad_aot_bf16_c2b_9c54b714158956cea41e",
    "gfx950_conv_wgrad_aot_bf16_c2b_a229886e740d5ffeb002",
    "gfx950_conv_wgrad_aot_bf16_c2b_aee93a6d52da5bf196c2",
    "gfx950_conv_wgrad_aot_bf16_c2b_b3e1dedafe7a52299c54",
    "gfx950_conv_wgrad_aot_bf16_c2b_b563cd49ea96558fa9d6",
    "gfx950_conv_wgrad_aot_bf16_c2b_b769e7c48cf859bca4b1",
    "gfx950_conv_wgrad_aot_bf16_c2b_b8ebd711ed1457edae20",
    "gfx950_conv_wgrad_aot_bf16_c2b_c0cb33f0cd0351f283b1",
    "gfx950_conv_wgrad_aot_bf16_c2b_e77f693e290f504997c9",
    "gfx950_conv_wgrad_aot_bf16_c2b_f721c44938025d86bc2e",
    "gfx950_conv_wgrad_aot_bf16_d59dfcfb944f1f17134efb0e2d2d23217142f2e3",
    "gfx950_conv_wgrad_aot_bf16_e9e3a1e388d7d51d9fe92619dcc964a27bced264",
    "gfx950_conv_wgrad_aot_bf16_ig_738dddc88dad5d7192e0",
    "gfx950_conv_wgrad_aot_bf16_ig_73af601fd5bb57f5a9f2",
    "gfx950_conv_wgrad_aot_dw_bf16_2c6ca624e77f191994550ead01dd46f39fcc6b29",
    "gfx950_conv_wgrad_aot_dw_bf16_322a1ec532deb2be83b792b187fdba67af91ee73",
    "gfx950_conv_wgrad_aot_dw_bf16_aebc74fe3469b297b49139b35e8a790b8eef3b53",
    "gfx950_conv_wgrad_aot_dw_bf16_fbaabb3bd24c23fd5c9333ad5b02938ee5b90afe",
    "gfx950_conv_wgrad_aot_dw_fp16_192d50159c01fa025576d2bd8313f17535b4634d",
    "gfx950_conv_wgrad_aot_dw_fp16_71efb20173875efe63512e621699993e4e0e6c3b",
    "gfx950_conv_wgrad_aot_dw_fp16_d5d771f7aa20d52bcf0ac676a6bf56fd560799e1",
    "gfx950_conv_wgrad_aot_dw_fp16_e2a92230a9498fe0665c093fbd21c95e1a5e0b98",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_030746202d6e5c65f2aaa2922f1cabe705d0cbe9",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_15ffc214bc009f54a98520f43b25b3e48d7432f8",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_1b6df8981cff00da5b4aa219b9d6c608b7f67e2e",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_40aeda38e78f338f2037a63cce20279c19a5ce01",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_54c22564f35cc2f9cd1b3146dff4d2b56d5901c2",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_5e6ed09d85a41a64de9903b3934680335ab6ecc2",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_645813569096589705754887cd558359e90d3638",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_70a89a6cd7eddbc7e928adf7db4640b1830bf037",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_94abfb0da005f6e3e6ddb31927c03e1ec5bc104d",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_9a7f5c72c1ce73a1736298dd32b7d8bfd2550815",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a3fdf94d18126c73e0f41ac13a4c14e585e42051",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a4ac725d2123d486ea73cc40227634a81b20ad50",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a5d8c37966b25606ec6eff9567ae431e6f266439",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_b77e522203823aa4c1cd6d886a19bf8d0568c08b",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_d5fdd7305a49736d9a41f17d5c281dde6be8246f",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_f93e8aa866aefdf351cce43db6d5c7580d65e93d",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_11212d38dd56afb4dee8342360894226aa7ef454",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_1273a06f143616ba8152849e9e962f7187d0e7d5",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_332396ca2e0339184c34b36ece9df9b67e87d3a9",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_549461c223550a60fd95c80d7ef25ca46d3abd77",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_5a9f154682cbfa4200fa6ce1d466adb522d415bb",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_5fa8d3153eb42f9a3ff508ce0218a861df4b5a8a",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_6fdc4105265d0af863b06af52fa2ca9e75be7fe7",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_732391ac57731a141a4decde618843972a5a5557",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_8aa071b8f7c3ee203609548c3cbd0f1604599922",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_a8db9f093b1a88a84acc0b34bc275515c1637c0a",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_aa825b1824d498265674330d35cdedf48de05595",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_b36662138ba499c9f2316c57f9a429d9e147a028",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_b954ca322bcfec75d2ff0dfc1e251956cf7d3c24",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_c433259f64108644cadddf58d47977c0c6664304",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_dd08f7325ae7a97628df27d4224fcf3f5737f1ca",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_fa2a8a5cc11bbbeb32548a7f25efbd2656188933",
    "gfx950_conv_wgrad_aot_fold_bf16_14ad68a12fff80d234b68e61eed61188bd2f5230",
    "gfx950_conv_wgrad_aot_fold_bf16_801428a901490914a0b1779fcad82c4d3dd991de",
    "gfx950_conv_wgrad_aot_fold_bf16_8381214693a0bb0b9cde0936052823cd6aebc286",
    "gfx950_conv_wgrad_aot_fold_bf16_945853360ccee1f5b760bbd391a683b67449d8a7",
    "gfx950_conv_wgrad_aot_fold_bf16_9bc84993c2c4a7531f8af60441eab7a278b62498",
    "gfx950_conv_wgrad_aot_fold_bf16_b0b72bea623801cb0c7802742cd0dd532dfb1c48",
    "gfx950_conv_wgrad_aot_fold_bf16_f4aa65333ce88819e732f1476a56538e3ba5c4ae",
    "gfx950_conv_wgrad_aot_fold_fp16_1a9f2348e99701886df08ad15b3f5fadee81099d",
    "gfx950_conv_wgrad_aot_fold_fp16_5d8860d5ffc55980dd17f6e685d9280f14d9d72e",
    "gfx950_conv_wgrad_aot_fold_fp16_5ea7083496c956cca9b00f3039cad6b438e35ab6",
    "gfx950_conv_wgrad_aot_fold_fp16_79da9c2a04f8f24f2cddc45a9c7dc372780aab53",
    "gfx950_conv_wgrad_aot_fold_fp16_a174e3539d642ef9bace9aaf523a9d093d335c10",
    "gfx950_conv_wgrad_aot_fold_fp16_a9f3357a012ce596b11f9aaab02345c1f4b1aeaa",
    "gfx950_conv_wgrad_aot_fold_fp16_e1386176a3a81ddc3e751ce389e8aa4afee6ec36",
    "gfx950_conv_wgrad_aot_fp16_0155f17b28bc5dbad7b10bdf4391ac8a2bc5a847",
    "gfx950_conv_wgrad_aot_fp16_0c927a9690b24d2945f9fbc02ce656df4a384d35",
    "gfx950_conv_wgrad_aot_fp16_19c1810814646eed22e3d10e1257b6ffb1595ac7",
    "gfx950_conv_wgrad_aot_fp16_1c5e198ba49fe927ebf09d1b59a6eefdd8ea12e5",
    "gfx950_conv_wgrad_aot_fp16_1ec1dccec3ce4483268dd37bca85d12e563ef2af",
    "gfx950_conv_wgrad_aot_fp16_345019131a79cc72ef5be4792e44dca0218e787c",
    "gfx950_conv_wgrad_aot_fp16_427623201d01c0e528b8fadfe70d6c65d93afc88",
    "gfx950_conv_wgrad_aot_fp16_4535055f63ce3e3add05994de970e547761a95f5",
    "gfx950_conv_wgrad_aot_fp16_5afb1aa9d6c7bc658383bd2a4bfe82c12ce10033",
    "gfx950_conv_wgrad_aot_fp16_5f872900d8ad7fd3057a2e708f0fee6759be13bb",
    "gfx950_conv_wgrad_aot_fp16_6136a7926d90fd41662403179d57134b1d44d426",
    "gfx950_conv_wgrad_aot_fp16_645e5580ed8f20b43d6358e4a682ac976036d83b",
    "gfx950_conv_wgrad_aot_fp16_66414737505783759680bf4c160e953071a491db",
    "gfx950_conv_wgrad_aot_fp16_696b87581bedab08b41202baedc9e9fa1d6713de",
    "gfx950_conv_wgrad_aot_fp16_69d40bbaff576db5d98dc8b9f5d6864293215bc1",
    "gfx950_conv_wgrad_aot_fp16_6f969df141658b6d5363e96222c325c0630f2d33",
    "gfx950_conv_wgrad_aot_fp16_7c02710f3300d0a12f23b8a572d8b612ca4a7b0c",
    "gfx950_conv_wgrad_aot_fp16_7e1732ea2bd5f76927d84ed0d0fcd83275fdf820",
    "gfx950_conv_wgrad_aot_fp16_803ad3e6f4ee53d471813daa2c458da0b88307c6",
    "gfx950_conv_wgrad_aot_fp16_91ac09c63be649650fd925d7576bebd56b1666f5",
    "gfx950_conv_wgrad_aot_fp16_91ca2ac76153e2b27bc19b05058d48a876dc00e5",
    "gfx950_conv_wgrad_aot_fp16_960e1d3fd365b46b9bb2b4c73d580fba9d088ebc",
    "gfx950_conv_wgrad_aot_fp16_968b1d5f2879feea5f323aa1ed292185a9ac9207",
    "gfx950_conv_wgrad_aot_fp16_aa7e2276948425690e99900c90a8d25293fdce9b",
    "gfx950_conv_wgrad_aot_fp16_ad53be2698b2a2ede8b36bb4236b1afeed39a8e3",
    "gfx950_conv_wgrad_aot_fp16_aef5d872f948fb1c2a06d2606f0ccbbaace6949c",
    "gfx950_conv_wgrad_aot_fp16_c2b_21ba617d6b6b54069754",
    "gfx950_conv_wgrad_aot_fp16_c2b_26956c99c05e524491f9",
    "gfx950_conv_wgrad_aot_fp16_c2b_44696a383b505fb5835e",
    "gfx950_conv_wgrad_aot_fp16_c2b_49addd69c4e852178893",
    "gfx950_conv_wgrad_aot_fp16_c2b_511678a909d75dc98435",
    "gfx950_conv_wgrad_aot_fp16_c2b_56fa73b1c5405e079a6c",
    "gfx950_conv_wgrad_aot_fp16_c2b_5c96a423eb895a6aaa9f",
    "gfx950_conv_wgrad_aot_fp16_c2b_5f683063c82e5d59a6ad",
    "gfx950_conv_wgrad_aot_fp16_c2b_76775017156f588383a9",
    "gfx950_conv_wgrad_aot_fp16_c2b_879f80205111558b9974",
    "gfx950_conv_wgrad_aot_fp16_c2b_8fec8ad5fb6c5c69a044",
    "gfx950_conv_wgrad_aot_fp16_c2b_95b011708d765961af05",
    "gfx950_conv_wgrad_aot_fp16_c2b_9bcf35d8c5ec5fb49e72",
    "gfx950_conv_wgrad_aot_fp16_c2b_aac0df9cc2a65de28d18",
    "gfx950_conv_wgrad_aot_fp16_c2b_bd7dcacdf54a5e22887b",
    "gfx950_conv_wgrad_aot_fp16_c2b_ccbbc4efb97a59e99f62",
    "gfx950_conv_wgrad_aot_fp16_c2b_d6c1cdebc2d958f0b71c",
    "gfx950_conv_wgrad_aot_fp16_c2b_dced4cf68ca053ddb2ee",
    "gfx950_conv_wgrad_aot_fp16_c2b_f057e88fc78458789c7f",
    "gfx950_conv_wgrad_aot_fp16_c2b_fd65a9d5c5a253bfb318",
    "gfx950_conv_wgrad_aot_fp16_d5070ffe34c85eae6b0e35e051a94d6ead6c0298",
    "gfx950_conv_wgrad_aot_fp16_e77aef05338ddcec4faa9eadc9d4f72e2d6434c2",
    "gfx950_conv_wgrad_aot_fp16_eb37002c4777ab9b5de1ecb46f8d11def4f80dd7",
    "gfx950_conv_wgrad_aot_fp16_ed8245200161594b4a1433c68fa37326e0d8ae2d",
    "gfx950_conv_wgrad_aot_fp16_f729ccb14cf284b00ab13a8988e6bde6e7bf82b2",
    "gfx950_conv_wgrad_aot_fp16_f88ffe5cbb783da674f0a73909f28720bae26a22",
    "gfx950_conv_wgrad_aot_fp16_fe17ba12e83468a4c2d0968c6ea2db03c84c8bd0",
    "gfx950_conv_wgrad_aot_fp16_ig_b913009943b45e3a8670",
    "gfx950_conv_wgrad_aot_fp16_ig_f7b713f412805d67b7d6",
    "gfx950_conv_wgrad_aot_fx_bf16_0dc2969a02d887a762001134b82e3e16daead58b",
    "gfx950_conv_wgrad_aot_fx_bf16_2be0b17310b516396254232c89fce2d09eb97557",
    "gfx950_conv_wgrad_aot_fx_bf16_31f661154498c7d0b65834502e6546646ea0bfa3",
    "gfx950_conv_wgrad_aot_fx_bf16_51e248d931a1eacd452d718d2be4563dabba578e",
    "gfx950_conv_wgrad_aot_fx_bf16_8b82146c17d0c61a45aa4ec2e3a7c043426c0c5b",
    "gfx950_conv_wgrad_aot_fx_bf16_ed48b43c0e85a25a8c3b8a947abe7c160c927437",
    "gfx950_conv_wgrad_aot_fx_fp16_016244b42eb7dfac7551a874a0d45c6ca411d4e1",
    "gfx950_conv_wgrad_aot_fx_fp16_1de6c871618b9619822614e198fe81a98337ca03",
    "gfx950_conv_wgrad_aot_fx_fp16_2f0acac3a401df9d5b4663a18c6c439a317d0818",
    "gfx950_conv_wgrad_aot_fx_fp16_2f36e0a4683ad26b163436ae3f5651f3487e56de",
    "gfx950_conv_wgrad_aot_fx_fp16_bcc87eaa1b66ffbfc52a8dec94ba8171476b05ee",
    "gfx950_conv_wgrad_aot_fx_fp16_be4ca28809137985447d25f8efac895e4c37cd2f",
    "gfx950_conv_wgrad_aot_gather_bf16_4d101b0de2f6204e864d950123ce8ffd986957b0",
    "gfx950_conv_wgrad_aot_gather_bf16_502fb9a198b8d9181f926bbb78d5a4594e68b4c4",
    "gfx950_conv_wgrad_aot_gather_bf16_673b21e34f965fddb052502b5d578f20c1c49533",
    "gfx950_conv_wgrad_aot_gather_bf16_711f17a6f723150556cd071e4242cd1d30df28f6",
    "gfx950_conv_wgrad_aot_gather_bf16_84538d773797036902b5b2910aea5e9dea94c75b",
    "gfx950_conv_wgrad_aot_gather_bf16_bed96e4a9ee47b9ef426aa4132d989ce2a15e91f",
    "gfx950_conv_wgrad_aot_gather_bf16_cdfaddd7fc749b2e68bfad93695ea1c878d61ca3",
    "gfx950_conv_wgrad_aot_gather_fp16_0501dd49e4d38ed16f6555e08eea97589c604b83",
    "gfx950_conv_wgrad_aot_gather_fp16_2e19e581b79a348ba0faec82d56e6242f32476ab",
    "gfx950_conv_wgrad_aot_gather_fp16_51f44578cd0a60396af00574a345fd05fdfb3e49",
    "gfx950_conv_wgrad_aot_gather_fp16_90469ac5cc09ac058e53f5ef7070ebb93fd852f5",
    "gfx950_conv_wgrad_aot_gather_fp16_cf00fa669e1d88d86b1a62cbb9f1235e124bd450",
    "gfx950_conv_wgrad_aot_gather_fp16_f2fce11962b58620424ed8eb789113cdda921b14",
    "gfx950_conv_wgrad_aot_gather_fp16_fd099c0a33a468bb08b45706ddd239348422b93d",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_22fa0dd3c1f50c04eef3b16bf1567f581ab7e151",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_7f290d08a18a9a59b7e213504a68ed9eabc77211",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_9d8f1fcdb24663edf94cb582fe21a72c41005b46",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_16bdca3a38e38f717c0b95c28838420d1c44fdd7",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_29cf4b00565fd9bb8bbe3e93feb808ec55dc2d7c",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_aaaa8cd3b64bdbc89fe2f33345757bd69434a91e",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_08967e2acec8f92db99d",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_0b0c6853eb7ecc036810",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_0d99f0b9a577b4bc0f93",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_0e92b034a754203fa198",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_10d4c7952eecc780e2c5",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_116d2bd8c2e9dbb3ba41",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_1e25b394befb8d8e5b03",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_1feb77d379d242c4c3b2",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_22fa7ccc4749eeb59368",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_2902a27a2fc9bfc64329",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_2a4261a503f2c5ed6faa",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_36519186d121bf4285d7",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_39259b0bc7cb0718b6c1",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_39e115c88f4e6aba08b9",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_3b43573bf0164d47ae1e",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_3c15e11aad052e4a879f",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_3d4f8c9965fb69bf33b6",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_47bb7991b358879c592a",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_4b6be8ced46ed8cb9139",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_4c66bbb78dfe870339d5",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_5195bba1bb4403f78d45",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_54fa9a2dc64ccb04f823",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_586f52d1dc939d63319d",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_5a90b0962b2c550e2640",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_5b0283b373897581f273",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_5c46e7a3825ba181b074",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_606d6d14cdb5aeaf4852",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_60865e4f4a2d3c7cf81b",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_66537bc3fd2b10e79b1b",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_69719b7cb4aa18f43072",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_6a308de17d1096211658",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7119234f365cd5cd6745",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_71217bc3f83323a449a4",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7148eb6a8ba414163ab6",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_73daaec5bcc1fa203222",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7741216a9a9c3c925abe",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_779c93a018e55ad9be88",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7a23aebea430a496011a",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7b07b8fc47c70446ee77",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7b5773455fd948b08ed0",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7b67281130f74bc553b4",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7b89295ae638b283d07f",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_7fccfa230a3b80a89c27",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_80dbd544b2c523f520d8",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_84f95c160c6996567547",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_86ed42632189c977e659",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_8f6fbb5d00b043d7a87b",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_9ac2c1336503472fe36b",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_9b17effc0fc2a86dcf71",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_9b6ce536d0c4b2fa4074",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_9b75e7df0d64ce6534cb",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_9bddfbe6beca8734f50a",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_9dc495c8523df7103c3a",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_a3d17bf25c6870c92062",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_a47557e4a2441607e55f",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_aa6dbef29a8e90d050c3",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_abc8fe016cc47e6dbe6e",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_acdfe178c0c397248e7c",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_ace8a12c95f613823c49",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_b32322993e3373b8df3a",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_b980f8cc2b32227baea4",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_b9f6eeda029d76db4af9",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_ba67968460d3398f3f14",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_bad1c90f7a7bb70a5a5d",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_bf5405f196bf04da0175",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_c607eb1e564e0b8bfde1",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_cd382952f0c3922bb7b7",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_ce430a7c24c35ef5bf54",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_ceca26384759a2a206b8",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_e1feb64e78132ca3bd29",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_e5be883c4c27ac56184d",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_ef720a09bb3779d5bc32",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_f40a1e7d85d6497ca2d9",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_f6c15547e6619feea659",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_f7127ce474f67a0a207c",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_f9a0721fb084e726d685",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_fb2ee1628315f545e293",
    "gfx950_conv_wgrad_aot_nchw_native_bf16_fbb5f84b04045c2a1347",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_042716961585dea21acc",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_079b3a9e951d09087197",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_0a62e133a4f953c547d0",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_13f1f4fbfd4e62c2db2e",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_1a78e9a558534af286c5",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_204f8fe7621ca4f0d50b",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_234f9bd6347bf3d665a9",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_24efdf80ebe9f0cc3654",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_2665753b187124b12a12",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_26b3ad23af840929271a",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_27ea0cc61f58fcb16cd2",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_2caedbe036dc61d48c48",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_2fc5d8053f89c9a077da",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_32a90e8f5797522c88c5",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_36431d27efa110a937af",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_36e83edd9765b2b41dbf",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_3ae7d8ed3b50c0e149b4",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_3b59ba9917237b2df134",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_3c862c6b94714fd7d58e",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_3f8e57b7297c1ea6142d",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_402d987f81fae8daedc0",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_4064612cb0e4618f881a",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_43b5406a17d94b2ea04f",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_46b0e8ff9e7132eef7cf",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_4715afb1ada1f4efc5a8",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_47c774691ade4d794ff2",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_490f3629f9bbf32eff1c",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_4d847f1195e2ea54f458",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_4fb9139fc998d5683acb",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_50a27ad5fdd6a403b2d3",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_5509430d141ec4eaa91d",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_5611e3791eb645504620",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_5e6d825402e82e5af067",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_61f828985f1eeeec1729",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_7458d027dca14a0da5f3",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_757f907cd5bdb43ff348",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_75dcf3d12ee73019683e",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_7b08bc2a3181441532cf",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_880d7d1a4a3a7e245440",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_8c11de26fced1ed49cdf",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_9777c754f5bd0adee6ac",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_9842177263d0845c4d42",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_996bc221b9a0cf06ed3d",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_99718108ed004b76924b",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_9a39ad0fd3beae74f506",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_9c874aef5bfff15b5397",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a2074b8aa547781cb433",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a31671b129a756d5650f",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a35e99672b6779c96b41",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a37d0c81ba6cdb5223bb",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a385edc7c4dad601c9d0",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a75eb23c313e29500200",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_a97a6db01a180d81a3c5",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_ab3f1f4c718bd6be993d",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_ad9f19ae5e7e5bf45419",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_b6285a10e34bddf858c5",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_b970a8f58ac05942e8a5",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_b980e90f3a526dbfe58c",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_bf802e6a51dd0ebcb7d9",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_c1c47d55fd0060f92f9c",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_c38b1332caa572d2a0c5",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_cc81373a630d27bf7c98",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_cd4f15782b065f031067",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_cfbf2aa1ab5300734d2d",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_d706c0591abf28019d29",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_dc79877d1c9573eb0b82",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_dc9813c624abb61b0ca6",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_dceaa54cd98768144a91",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_ddb3fccae20e978c2098",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_de4810d1308ac89e6f2e",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_e182300ee06d317a3771",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_e2fb44c797c8016bed0e",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_e529f6fd91e634e10361",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_e697f53677d5fbd45d6a",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_ee30da2fbc1954c334a6",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_f3a753ba9c16a1b27961",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_f41b9fa1dc16c9325af8",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_f4b714f2b1c2b8d49617",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_f6115d854171a01be1e2",
    "gfx950_conv_wgrad_aot_nchw_native_fp16_fa33c920ee85143033f7",
    "gfx950_conv_wgrad_aot_nchw_prep",
    "gfx950_conv_wgrad_aot_nchw_tail",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_cols_v1",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_cols_v2",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_cols_v4",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_cols_v8",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_rows_v1",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_rows_v2",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_rows_v4",
    "gfx950_conv_wgrad_aot_nchw_transpose_narrow_rows_v8",
    "gfx950_conv_wgrad_aot_nchw_transpose_u8",
    "gfx950_conv_wgrad_aot_nchw_transpose_u8_tall",
    "gfx950_conv_wgrad_aot_nchw_transpose_v1",
    "gfx950_conv_wgrad_aot_nchw_transpose_v2",
    "gfx950_conv_wgrad_aot_nchw_transpose_v4",
    "gfx950_conv_wgrad_aot_nchw_transpose_v8",
    "gfx950_conv_wgrad_aot_reduce_bf16_a658e683e01ece6fef434fb83e3570c1e646f67a",
    "gfx950_conv_wgrad_aot_reduce_bf16_be4f85b538e1a8f75468ad848c095c58aab97244",
    "gfx950_conv_wgrad_aot_reduce_bf16_c24c8397cf0905f9b39794b61292ef122a927a52",
    "gfx950_conv_wgrad_aot_reduce_bf16_ce3afc2aae68ff1f6237d0352ff622f607cf664a",
    "gfx950_conv_wgrad_aot_reduce_fp16_d4130966ee0eec7ccf4c767849aff707c6f07840",
    "gfx950_conv_wgrad_aot_reduce_fp16_e2dae08d93aae9454606f74f265c3dd050131d68",
    "gfx950_conv_wgrad_aot_tiled_bf16_163f8af78276a575be875f68171f8caed9470d4a",
    "gfx950_conv_wgrad_aot_tiled_bf16_341c62d2298a76b5a4c59f30e86fe6ed5819f899",
    "gfx950_conv_wgrad_aot_tiled_bf16_3d6f3957e8a7b441b86a2b581f055a0e22d7afd4",
    "gfx950_conv_wgrad_aot_tiled_bf16_4478c8d639d51b134f671434b0d3c7d4a80ddeca",
    "gfx950_conv_wgrad_aot_tiled_bf16_68df168200b383bd21c73932cf29d4e90c8538ae",
    "gfx950_conv_wgrad_aot_tiled_bf16_7845513acc0ea4ec3bf0579a35de6b5fd7be8cb7",
    "gfx950_conv_wgrad_aot_tiled_bf16_804b7272c9a200df36f402eb75be997180e989ed",
    "gfx950_conv_wgrad_aot_tiled_bf16_8661b50b98608c483895b77c912af134b69c68d5",
    "gfx950_conv_wgrad_aot_tiled_bf16_b74d85ab4116f44a521fbca49352450a07d1ce58",
    "gfx950_conv_wgrad_aot_tiled_bf16_d088681a2947b363286a2b7dbc701c77c98c5e88",
    "gfx950_conv_wgrad_aot_tiled_bf16_d508b4c856469e36390c4f24d2096466341ab4c4",
    "gfx950_conv_wgrad_aot_tiled_fp16_23f2f48aaff5e0acf53f7d6f231f59af52ae8ce6",
    "gfx950_conv_wgrad_aot_tiled_fp16_2fe231cf8a7ba3aaf45e633837970988d6498874",
    "gfx950_conv_wgrad_aot_tiled_fp16_65477f217f6c6b267ce12ce6232ba476398e8c50",
    "gfx950_conv_wgrad_aot_tiled_fp16_9d7a016f915eedef56479b2fc1455fdbdf6e2f80",
    "gfx950_conv_wgrad_aot_tiled_fp16_b00e0909dbd2ad2fb5f164ac7da0a770953d93af",
    "gfx950_conv_wgrad_aot_tiled_fp16_b2083b24470884d1b853bb7dc54ec709985ded2a",
    "gfx950_conv_wgrad_aot_tiled_fp16_b2168f7f80a39a1d95f4c9bae00cb606ee789f86",
    "gfx950_conv_wgrad_aot_tiled_fp16_c9ec28f8cf69eb69d05eccc1e427034e2fa1170e",
    "gfx950_conv_wgrad_aot_tiled_fp16_e72805e3bd96c216762952030fb893d360cfbed1",
    "gfx950_conv_wgrad_aot_tiled_fp16_e813c3e4ba2108c01638cffb0699882407b188d2",
    "gfx950_conv_wgrad_aot_tiled_fp16_f49a49f56642cddf7e019570d9ed71791c91e4a1",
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
        {"gfx950", ExpectedInventory{nameSet(ARCH0_PACK_NAMES), nameSet(ARCH0_KERNEL_NAMES)}},
    };
    return s_expected;
}

/// The runtime source kind every kernel must declare at the loader. A packaged bundle
/// is lowered to a kpack archive first, so the authored builder kind is not what
/// arrives.
constexpr ingestor::KernelSourceKind EXPECTED_SOURCE_KIND = ingestor::KernelSourceKind::KPACK;

class TestGfx950ConvWgradAotPacks : public ::testing::Test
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
            return set.engine.name == "hipkernel:Gfx950ConvWgradAot";
        });
        ASSERT_NE(match, sets.end())
            << "descriptor set 'hipkernel:Gfx950ConvWgradAot' did not load. Either its "
               "descriptors were never installed under the tree this binary reads, or "
               "its pack failed to register its native symbols and every descriptor "
               "naming one of them was dropped.";
        _set = &*match;
    }

    std::string _arch;
    const ExpectedInventory* _expected = nullptr;
    const ingestor::DescriptorSet* _set = nullptr;
};

TEST_F(TestGfx950ConvWgradAotPacks, LoadsExactlyTheEmittedPacks)
{
    std::set<std::string> loaded;
    for(const auto& pack : _set->packs)
    {
        loaded.insert(pack.name);
    }
    // Set equality, not a count: a missing pack and an extra one cancel in a count.
    EXPECT_EQ(loaded, _expected->packNames);
}

TEST_F(TestGfx950ConvWgradAotPacks, LoadsExactlyTheEmittedKernels)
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

TEST_F(TestGfx950ConvWgradAotPacks, EveryLoadedDescriptorCoversTheRequestedArch)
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

TEST_F(TestGfx950ConvWgradAotPacks, EveryKernelDeclaresTheEmittedRuntimeSourceKind)
{
    for(const auto& pack : _set->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            // A multi-launch kernel (the native NCHW ones) keeps a default `source`; the
            // kinds it ships are its `sources` entries'.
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

/// The pack registers its score symbol (planScore, the fallback order when the bound ranker
/// does not load); a descriptor naming an unregistered one is dropped.
TEST_F(TestGfx950ConvWgradAotPacks, RegistersItsScoreSymbol)
{
    EXPECT_TRUE(ingestor::ScoreRegistry::isRegistered("hipkernel.gfx950_conv_wgrad_aot.score"));
}

TEST_F(TestGfx950ConvWgradAotPacks, DeclaresTheConfiguredSdkVersion)
{
    EXPECT_EQ(_set->engine.sdkVersion, hipdnn_data_sdk::utilities::Version{std::string("1.3.0")});
}

TEST_F(TestGfx950ConvWgradAotPacks, ExposesTheConfiguredKnobs)
{
    ASSERT_EQ(_set->engine.knobs.size(), 61U);
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "kernel_family"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "direct_variant"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "tile_m"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "tile_n"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "tile_k"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "warp_m"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "warp_n"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "warp_tile_m"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "warp_tile_n"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "warp_tile_k"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "pipeline"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "epilogue"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "vector_size_a"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "vector_size_b"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "vector_size_c"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "lds_k_outer"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "grouped"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "async_dma"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "unroll_k"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "lds_k_pad"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "lds_layout"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "group_merge"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "ws_replicas"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "prefetch_addr"),
              _set->engine.knobs.end());
    EXPECT_NE(
        std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "prefetch_global_regs"),
        _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "split_k"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "two_stage"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "ho_per_block"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "mfma_k"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "waves_c"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "waves_k"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "waves_q"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "prefetch"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "row_unroll"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "rows_per_seg"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "target_blocks"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "unfold_n"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "wave_c16"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "wave_k16"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "pingpong"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "pp_tight"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "q_groups"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "row_tail"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "gpack"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "one_split"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "dw16"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "lanes_c"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "lanes_w"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "lane_ch"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "xcd_pair"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "channels"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "strip"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "threads"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "q_tiles"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "rows_per_chunk"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "swz"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "gather_grouped"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "wave_q4"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "taps"),
              _set->engine.knobs.end());
    EXPECT_NE(std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "reduce_ws_replicas"),
              _set->engine.knobs.end());
    EXPECT_NE(
        std::find(_set->engine.knobs.begin(), _set->engine.knobs.end(), "atomic_16bit_split_k"),
        _set->engine.knobs.end());
}

TEST_F(TestGfx950ConvWgradAotPacks, DeclaresItsConfiguredBehaviorNotes)
{
    const auto& notes = _set->engine.behaviorNotes;
    EXPECT_NE(std::find(notes.begin(),
                        notes.end(),
                        static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE)),
              notes.end());
}

/// UMD policy, this engine's shape: a SINGLE-pack engine, or one catalog sharded across
/// packs that declare no discriminator, carries no graph-scoped criterion -- its own
/// graph_match admits the node type and validates shape. Mirrors TestConvFwdPack.cpp's
/// HasAGraphMatchAndOneKernelMatcher.
TEST_F(TestGfx950ConvWgradAotPacks, CarriesNoGraphScopedMatcher)
{
    EXPECT_FALSE(_set->engine.graphMatchNativeSymbol.empty());
    const auto graphScoped
        = std::count_if(_set->matchers.begin(), _set->matchers.end(), [](const auto& matcher) {
              return matcher.scope == ingestor::MatchScope::GRAPH;
          });
    EXPECT_EQ(graphScoped, 0);
}

TEST_F(TestGfx950ConvWgradAotPacks, CarriesExactlyOneSharedKernelScopedMatcher)
{
    const auto kernelScoped
        = std::count_if(_set->matchers.begin(), _set->matchers.end(), [](const auto& matcher) {
              return matcher.scope == ingestor::MatchScope::KERNEL;
          });
    EXPECT_EQ(kernelScoped, 1);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
