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
constexpr std::array<const char*, 19> ARCH0_PACK_NAMES = {
    "hipkernel:gfx950_conv_wgrad_aot_bf16_direct",
    "hipkernel:gfx950_conv_wgrad_aot_bf16_implicit",
    "hipkernel:gfx950_conv_wgrad_aot_fp16_direct",
    "hipkernel:gfx950_conv_wgrad_aot_fp16_implicit",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_prep",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_tail",
    "hipkernel:gfx950_conv_wgrad_aot_nchw_transpose",
    "hipkernel:gfx950_conv_wgrad_aot_3d_fold",
    "hipkernel:gfx950_conv_wgrad_aot_3d_grouped",
    "hipkernel:gfx950_conv_wgrad_aot_3d_single",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_dw_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_resample",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_grouped_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_igw_single_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_igw_split_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_dw_v2_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_igw_single_v2_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_ncdhw_igw_split_v2_fp16",
    "hipkernel:gfx950_conv_wgrad_aot_3d_fold_even",
};
constexpr std::array<const char*, 562> ARCH0_KERNEL_NAMES = {
    "gfx950_conv_wgrad_aot_bf16_0061f3ab759a9eb70c3e622ed24964ef2993d709",
    "gfx950_conv_wgrad_aot_bf16_03a2045fa5bd73f7e46fbd0dbb8b6014f717f155",
    "gfx950_conv_wgrad_aot_bf16_04c041345d3719df1cdc92ff88ef3c68eda8e18f",
    "gfx950_conv_wgrad_aot_bf16_0934541e3a7c7783d7dc48ab26e5abb8ec84cc03",
    "gfx950_conv_wgrad_aot_bf16_0aca5092d4d0882a694bd3e7991ebd50ca2993b1",
    "gfx950_conv_wgrad_aot_bf16_0b8bffeb916cbfe0b4798d1ac08b0d925ae31ca4",
    "gfx950_conv_wgrad_aot_bf16_0e132f4c7c211de2c88330acfb99e44b9de82b55",
    "gfx950_conv_wgrad_aot_bf16_11cda9c238091592082b89d2a375f561a1ed752f",
    "gfx950_conv_wgrad_aot_bf16_135545b5cbb9d7f8e36c7892c238f17875e77d69",
    "gfx950_conv_wgrad_aot_bf16_146e6469f9d54a2c28e6883770f164a567f9b8c7",
    "gfx950_conv_wgrad_aot_bf16_15a948386e0f0624aaddb14e938e59ab8299e57f",
    "gfx950_conv_wgrad_aot_bf16_181efbbe94bebb384c918eadeed227586432f4ce",
    "gfx950_conv_wgrad_aot_bf16_18ea278d6c5426b75ccb89728066659d076044b1",
    "gfx950_conv_wgrad_aot_bf16_1a1b8ea1a9c9b02d5c8b4c38f21dade8076d911b",
    "gfx950_conv_wgrad_aot_bf16_1d862ee3ebe4521c688820399cd934c63a3cfcc5",
    "gfx950_conv_wgrad_aot_bf16_1dc746b7e410baec50077526a9da3be9a07d2c54",
    "gfx950_conv_wgrad_aot_bf16_1e495f3465e0c25882f20c6e3e99dbe88222ca43",
    "gfx950_conv_wgrad_aot_bf16_22d4c4d830fb30277d539aa15c1be9eaa5f5a488",
    "gfx950_conv_wgrad_aot_bf16_293d7eb9fe9a99da74f80d1c26d11d2bd2e59dee",
    "gfx950_conv_wgrad_aot_bf16_2af0e355f8092da075a1698c0b475b19daa2c9f0",
    "gfx950_conv_wgrad_aot_bf16_315c4083ff9a4d92b1d70632fecdc0f88d39e90e",
    "gfx950_conv_wgrad_aot_bf16_32e45bb97e39b89107f78a5932b3bf04d978b31e",
    "gfx950_conv_wgrad_aot_bf16_332109fdb58399e1473a76f7a637421bd1a39e4a",
    "gfx950_conv_wgrad_aot_bf16_338156c424cfef49d0eb66afe9f6a8dc59308c52",
    "gfx950_conv_wgrad_aot_bf16_34592331b2a0544d2937c5465de563b34e4e8273",
    "gfx950_conv_wgrad_aot_bf16_3852c89fb2cbb675189968a88776beba6c165f7e",
    "gfx950_conv_wgrad_aot_bf16_3b145f684899b947ac0c69ad889bc810ca7b0685",
    "gfx950_conv_wgrad_aot_bf16_3ee58bfc936872063e0a73a29b358322180fba42",
    "gfx950_conv_wgrad_aot_bf16_445f39569dcda14f0ac6d337a085e2cb22c5614a",
    "gfx950_conv_wgrad_aot_bf16_466f1aaebc833bc3c5aeb57e71ea7e55f076cd8e",
    "gfx950_conv_wgrad_aot_bf16_480769605b8f3eb226110ea8c42aa22df2ea2509",
    "gfx950_conv_wgrad_aot_bf16_494be8b6f0fe1d6d9f66e65213a61d475bc605ad",
    "gfx950_conv_wgrad_aot_bf16_499852814f14efca6e330246cf26bac2b12b0e4c",
    "gfx950_conv_wgrad_aot_bf16_4a3564fa53f5d5d77709ee531d8d6b85b59235d9",
    "gfx950_conv_wgrad_aot_bf16_4b2e6d7d6037fdfefbfb75ff8f0106f3f1fef15e",
    "gfx950_conv_wgrad_aot_bf16_4b99c1883e177698f7a3f8219b5a7b6540fa849f",
    "gfx950_conv_wgrad_aot_bf16_4c5bee183306286d53b2deca452ea43bd776ef45",
    "gfx950_conv_wgrad_aot_bf16_4d92a91a481425ad7ee14841db04da51b6cdf37a",
    "gfx950_conv_wgrad_aot_bf16_4f26481692eb9f77078608c639ffb7dd860e264b",
    "gfx950_conv_wgrad_aot_bf16_515a88c7b74f2c748f74e7eaeeb94d412eb2da5e",
    "gfx950_conv_wgrad_aot_bf16_540cebda015ff7abef9e3e90f76e510b0a0ab127",
    "gfx950_conv_wgrad_aot_bf16_549fb6d5e278dd08c2c3a83a902ec3c2fc3dd9ba",
    "gfx950_conv_wgrad_aot_bf16_58b035d7ddc44b16aa49b685feac2887d5155f04",
    "gfx950_conv_wgrad_aot_bf16_59392f028c905fb6950e8ff66bb6518c44362cea",
    "gfx950_conv_wgrad_aot_bf16_614f13a227a8b4a96164f194e93b8d603849e275",
    "gfx950_conv_wgrad_aot_bf16_63541dc0db580cf94092a2d726f74ba8c3e07bdc",
    "gfx950_conv_wgrad_aot_bf16_6793bb96c8fbd87d9bc4a58014fa7e150cc94514",
    "gfx950_conv_wgrad_aot_bf16_6afa46af8f049dbaabe6fa50247a1356ad9142f2",
    "gfx950_conv_wgrad_aot_bf16_6e29465c50c80d56be6c201ab828daa8f7ac0326",
    "gfx950_conv_wgrad_aot_bf16_6eb23aa9f2ffa542c719f4b56021cb01a0fa2ac8",
    "gfx950_conv_wgrad_aot_bf16_71847501e5356384fed11c05a39863997da195be",
    "gfx950_conv_wgrad_aot_bf16_734b2e497eebfb0f3c85b6ddba5d915bd5465724",
    "gfx950_conv_wgrad_aot_bf16_75e3313113222bb1c0f9d53fe12dc84e8d03331c",
    "gfx950_conv_wgrad_aot_bf16_769257e96660b2e69947c7d6659aa8f59689d28b",
    "gfx950_conv_wgrad_aot_bf16_785c636def2cb7a7cb0fdad315b155735a3a6c57",
    "gfx950_conv_wgrad_aot_bf16_7b7033fffdb450766efad8bc6d0de9545405a7f7",
    "gfx950_conv_wgrad_aot_bf16_7cf17c8e1e20a6ba73194d536f97ecc8cfb42379",
    "gfx950_conv_wgrad_aot_bf16_7f3cf53fa169f795c3e7489a9da759fd744970bb",
    "gfx950_conv_wgrad_aot_bf16_8819e91cc5ee565e48d3f08eda0eb233450e75f1",
    "gfx950_conv_wgrad_aot_bf16_88d0ed8da7c8f8a2df463f5b879d9d1b536ca78d",
    "gfx950_conv_wgrad_aot_bf16_8abef61e496765699c07c8fecf499ac5bbeece06",
    "gfx950_conv_wgrad_aot_bf16_8c8966c3f384550735988602621148ae4c8071f8",
    "gfx950_conv_wgrad_aot_bf16_94207f7947b71d223204f85fb4bfeaa36af4c28e",
    "gfx950_conv_wgrad_aot_bf16_943032de84a679a119baac9bfa28b7b641bdadad",
    "gfx950_conv_wgrad_aot_bf16_96788e2b749bb51ddf95a478450547906fc8b499",
    "gfx950_conv_wgrad_aot_bf16_974ca497c678e9382526eca1d9e0e0c5248bf688",
    "gfx950_conv_wgrad_aot_bf16_989d9c9ce6f499601af997b91a62f41f6bb2578d",
    "gfx950_conv_wgrad_aot_bf16_9a30f8546f887b012d7dd0b1f7ceaf8a5b45c1b8",
    "gfx950_conv_wgrad_aot_bf16_9ea03aa8b4b043861deb288ba7874d989f70751a",
    "gfx950_conv_wgrad_aot_bf16_9efe28b5b88dbe4b1eb636e6e0a2a6cced830301",
    "gfx950_conv_wgrad_aot_bf16_a11c2848fc8c32be70788f231fb6340cf6ebab78",
    "gfx950_conv_wgrad_aot_bf16_a1375c4c39159404eda3a966d6748d37608bc3d7",
    "gfx950_conv_wgrad_aot_bf16_a2458f6a1139c83ad46afb551d342ecaa7199a19",
    "gfx950_conv_wgrad_aot_bf16_a361b18c826aa5e4aa6fc95ee302a75e8e2577d2",
    "gfx950_conv_wgrad_aot_bf16_a5365940c9a83b46c93c11ea214922e4ce02ff33",
    "gfx950_conv_wgrad_aot_bf16_a7bff183c53dccd0cde4d91096ee39a51fe70479",
    "gfx950_conv_wgrad_aot_bf16_ab68b5a7df140190e9fb673935f34abe281b9064",
    "gfx950_conv_wgrad_aot_bf16_ac885071b6c02177aa3ca063f952f16a33d18238",
    "gfx950_conv_wgrad_aot_bf16_adf8b793fb1500b248e98a0a95c0bc3d648c23f1",
    "gfx950_conv_wgrad_aot_bf16_b47ecb942723c06a2c9a441b9343e1db31a73645",
    "gfx950_conv_wgrad_aot_bf16_b8f929a56f06281cbefda534b179dc978cbcbff3",
    "gfx950_conv_wgrad_aot_bf16_b99187841aa0eb668f3d5ad5cafa727ec33ab950",
    "gfx950_conv_wgrad_aot_bf16_bba74b079d2892829fe2be850ca197858e99d75f",
    "gfx950_conv_wgrad_aot_bf16_c2fec66babfe01237a4a458399404938d304053d",
    "gfx950_conv_wgrad_aot_bf16_c40dd121b1648de4575d0ebcee31cde81cc373ba",
    "gfx950_conv_wgrad_aot_bf16_c938caa0fc880fe1d05f7a6e9d7cb72a1360e84e",
    "gfx950_conv_wgrad_aot_bf16_c93af9e0014a3cfddb799c14e9dafa523fa9fe2b",
    "gfx950_conv_wgrad_aot_bf16_cc4abae7fa2070ceb00f37fd41420304402b0872",
    "gfx950_conv_wgrad_aot_bf16_cd627bcf8fd63ab675534e9f421966ea7d2a1575",
    "gfx950_conv_wgrad_aot_bf16_cdb11ed5785848c1bedf47322c3d1d87eed950b5",
    "gfx950_conv_wgrad_aot_bf16_d1bff9d19b62ddd61d5220d48bbc1a38aa8f51b7",
    "gfx950_conv_wgrad_aot_bf16_d1cc04996eb009a3b5879cc6bd78d471a17fefd6",
    "gfx950_conv_wgrad_aot_bf16_d4b3662f58b2a438116be4554b86a11e7f786bdd",
    "gfx950_conv_wgrad_aot_bf16_d7f1fd8ebcf7caeac9ed64e0d3b6e3f0fbef909a",
    "gfx950_conv_wgrad_aot_bf16_d8dd0e71cf92d326870d02ee4781ac3623ea9614",
    "gfx950_conv_wgrad_aot_bf16_db9a8ad1e5d2b0f7b5f13b64c31fc1e9e3017339",
    "gfx950_conv_wgrad_aot_bf16_dbcbba824d35f5cc518f388a45e064951ad429a0",
    "gfx950_conv_wgrad_aot_bf16_dd37cd3ac3b8db3b8d74e76289b93574fe5e51c0",
    "gfx950_conv_wgrad_aot_bf16_df3c416e1a294a28ade1aac4cc00283d07c6ff51",
    "gfx950_conv_wgrad_aot_bf16_e4e4e8b4fa11ac4ff7e5274741a2b09aaa3db743",
    "gfx950_conv_wgrad_aot_bf16_ee79a7d84a591c6f6f22f6aa1e5feaba59cf5d63",
    "gfx950_conv_wgrad_aot_bf16_efd1148113fa76d6d5c778fd5cc05df87b6dfb54",
    "gfx950_conv_wgrad_aot_bf16_f1489da3dccb01bb12cdfd0d07f6d644a1b3c854",
    "gfx950_conv_wgrad_aot_bf16_f4c52b58206d0877034d52c7c3a9e418ecc3ebdc",
    "gfx950_conv_wgrad_aot_bf16_f5aaffd7d54e202f5f75efc030094471327b9514",
    "gfx950_conv_wgrad_aot_bf16_f730e3ce56a1f4a5062fc26eb3582ea6e35467c0",
    "gfx950_conv_wgrad_aot_bf16_f75e826584ea3a5bd8978949976214d022d24c52",
    "gfx950_conv_wgrad_aot_bf16_f7f016ae36678940489934b8159240905a0e7e5e",
    "gfx950_conv_wgrad_aot_bf16_fbb1bf8baba4eb7cab2776cfcae8496352615eec",
    "gfx950_conv_wgrad_aot_bf16_fce2bc0b6b1a98e4c3ba7a30b3d151537ffb1687",
    "gfx950_conv_wgrad_aot_bf16_fe10ccc3eacae29f6242548251db6540b21f9cf9",
    "gfx950_conv_wgrad_aot_dw_bf16_02ad691cdcb00e89aac281f4fee5010212019354",
    "gfx950_conv_wgrad_aot_dw_bf16_2c6ca624e77f191994550ead01dd46f39fcc6b29",
    "gfx950_conv_wgrad_aot_dw_bf16_322a1ec532deb2be83b792b187fdba67af91ee73",
    "gfx950_conv_wgrad_aot_dw_bf16_381a2b4b5ada9d2244bf7c0571769e30221fd440",
    "gfx950_conv_wgrad_aot_dw_bf16_480dc1b179c9b72ca808f828438cf3a10cef7f97",
    "gfx950_conv_wgrad_aot_dw_bf16_5d1251b0c9a1ad2951fb5dd369b4d32e83643a3d",
    "gfx950_conv_wgrad_aot_dw_bf16_91b1c206d445cb4a96fb84de13b7ebf105646e75",
    "gfx950_conv_wgrad_aot_dw_bf16_9224051dfdf0723fb9cefdb8f9ddd466dd8c3f97",
    "gfx950_conv_wgrad_aot_dw_bf16_aebc74fe3469b297b49139b35e8a790b8eef3b53",
    "gfx950_conv_wgrad_aot_dw_bf16_d971d061237c221db42e62290bdea8a2281b26a1",
    "gfx950_conv_wgrad_aot_dw_bf16_f4de9917b166712d202b6c45aef092fd8b3b510e",
    "gfx950_conv_wgrad_aot_dw_bf16_fb8e3fd7fbb6e67a9295326729dd9a62a4dcff87",
    "gfx950_conv_wgrad_aot_dw_bf16_fbaabb3bd24c23fd5c9333ad5b02938ee5b90afe",
    "gfx950_conv_wgrad_aot_dw_bf16_fe50d9b6d2b3046404dd330a2d345238682ec433",
    "gfx950_conv_wgrad_aot_dw_fp16_192d50159c01fa025576d2bd8313f17535b4634d",
    "gfx950_conv_wgrad_aot_dw_fp16_349e24f6eacb20eeb814d03db6ab12174a8eccbb",
    "gfx950_conv_wgrad_aot_dw_fp16_4e544f6b67ba57e003ecbd55025d0a0c8dbae191",
    "gfx950_conv_wgrad_aot_dw_fp16_645c09cb24d19411443b33bc1f0acfc79df658ee",
    "gfx950_conv_wgrad_aot_dw_fp16_71efb20173875efe63512e621699993e4e0e6c3b",
    "gfx950_conv_wgrad_aot_dw_fp16_7c45bcebde6f510bd4051afaad34f3648a434ddb",
    "gfx950_conv_wgrad_aot_dw_fp16_814bf3b622a3e3fceb4d05cf418bdd71585f714f",
    "gfx950_conv_wgrad_aot_dw_fp16_88b8cef1496df6c9ab9ea495fbc171f152573b23",
    "gfx950_conv_wgrad_aot_dw_fp16_9624c92f362bcf93ed248355a45e30b6e6bcbe67",
    "gfx950_conv_wgrad_aot_dw_fp16_a271821c2215fd04c9ac5caeadeda8cf6c058ad0",
    "gfx950_conv_wgrad_aot_dw_fp16_c0cdc9d7f2a15670b50cd6df613665a320216f6e",
    "gfx950_conv_wgrad_aot_dw_fp16_ca393de77d5c621d99caab18f42144537c8757fd",
    "gfx950_conv_wgrad_aot_dw_fp16_d5d771f7aa20d52bcf0ac676a6bf56fd560799e1",
    "gfx950_conv_wgrad_aot_dw_fp16_e2a92230a9498fe0665c093fbd21c95e1a5e0b98",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_008af2904c707cc24b7180cb585a0035c6e14abc",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_030746202d6e5c65f2aaa2922f1cabe705d0cbe9",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_04b42473aa2658b261258f44e34da5aed89b3bd2",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_15ffc214bc009f54a98520f43b25b3e48d7432f8",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_1b6df8981cff00da5b4aa219b9d6c608b7f67e2e",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_23cf48f9d0fe8b2ce1e744c563fb6d6b40649969",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_27f047a24e0385d387cc0de8c9444c631421bcae",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_2b0df46d04d38a6a0bb0a32dbba978066872cf54",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_2e9a680c2080f7260b0b71b12339a2a37b36aa76",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_40aeda38e78f338f2037a63cce20279c19a5ce01",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_45ace3fe089a5160269e7a67d0c073f0024270ee",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_54c22564f35cc2f9cd1b3146dff4d2b56d5901c2",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_54de70619db018d8380f0f6720090b246c883cfe",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_577539a0fe5e7dba1b02729354e12658d230edab",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_5e6ed09d85a41a64de9903b3934680335ab6ecc2",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_61e56d5b146e1ca96f6dbff8daf2d83fc16251b0",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_645813569096589705754887cd558359e90d3638",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_70a89a6cd7eddbc7e928adf7db4640b1830bf037",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_72580836303f48738908d79d7bc4f5cd6b624122",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_7d665de83cc3041b1c43ead5f7464af419a0cb78",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_7e370eef830449e476f292c90bd73da20b10a234",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_810d0fc476d08b007014b2215ee1137cfa786644",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_94abfb0da005f6e3e6ddb31927c03e1ec5bc104d",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_9a7f5c72c1ce73a1736298dd32b7d8bfd2550815",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_9f39960d026360f6ba1a796916421d358b306054",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a3fdf94d18126c73e0f41ac13a4c14e585e42051",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a4ac725d2123d486ea73cc40227634a81b20ad50",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a5d8c37966b25606ec6eff9567ae431e6f266439",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a616d0e2705d5dfc5db2ecf6135d4eeffba2fcce",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_a816e99f34fe1289927e08457a25ef9d268717c0",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_b77e522203823aa4c1cd6d886a19bf8d0568c08b",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_d5fdd7305a49736d9a41f17d5c281dde6be8246f",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_f72c3500ab8916e85b3ceb7050497223b1a8fe0e",
    "gfx950_conv_wgrad_aot_dw_mfma_bf16_f93e8aa866aefdf351cce43db6d5c7580d65e93d",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_11212d38dd56afb4dee8342360894226aa7ef454",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_1273a06f143616ba8152849e9e962f7187d0e7d5",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_1c0d4dd2c33e53e936112a95f2d501ffc0f84d9d",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_1ddf824356f37a81fb146b5f28ae03a68b560e43",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_1e1a705ba961635a091dbc5bc398b5a1506a04a8",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_332396ca2e0339184c34b36ece9df9b67e87d3a9",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_488596f6ab2d4dc5c5339fe20fa6f9f77ceb13d7",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_49d759a0391e083b1f2c4c2535eb6fc0d535dd24",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_549461c223550a60fd95c80d7ef25ca46d3abd77",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_5574b62e2fa1d84c2fe90057c5be02b8fbf7c033",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_5a9f154682cbfa4200fa6ce1d466adb522d415bb",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_5fa8d3153eb42f9a3ff508ce0218a861df4b5a8a",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_69daeef09b0ef6dfd307b847b7dd1f98ef37c887",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_6fdc4105265d0af863b06af52fa2ca9e75be7fe7",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_732391ac57731a141a4decde618843972a5a5557",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_7a7f7a3b39fc976c3816e6c90bf397f17c8631bf",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_7ff6b7aae97baaf8d68b66952f2f3b4e90ef7de9",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_8aa071b8f7c3ee203609548c3cbd0f1604599922",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_a50a742961e7e30479a92911aeb8c9f6595850e1",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_a8db9f093b1a88a84acc0b34bc275515c1637c0a",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_aa825b1824d498265674330d35cdedf48de05595",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_b36662138ba499c9f2316c57f9a429d9e147a028",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_b954ca322bcfec75d2ff0dfc1e251956cf7d3c24",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_bea4ee43b1361d66497c6941f4f4b79f7cc9dfbf",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_c433259f64108644cadddf58d47977c0c6664304",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_c85bf82e04ae0b4e47284aa4941a9c1cec0d51d0",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_dd08f7325ae7a97628df27d4224fcf3f5737f1ca",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_dd673ab76cda28178f90878eb48eec296a2159f9",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_e0314985db3dc406d16d671e08bffbfc202cc2a8",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_e76ced2396e0b21b5df1921e5d0416b5c27ac6e7",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_eea9dd9a789f3739ac5c85fbe46db9cedc7b856a",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_fa2a8a5cc11bbbeb32548a7f25efbd2656188933",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_ff6f8947a158d03c933a611b87a1af1e4e86a23b",
    "gfx950_conv_wgrad_aot_dw_mfma_fp16_ff7991c884c32da545f39d8b6801cfca6b57075d",
    "gfx950_conv_wgrad_aot_fold_bf16_14ad68a12fff80d234b68e61eed61188bd2f5230",
    "gfx950_conv_wgrad_aot_fold_bf16_53a2f2133bfaaa3899e3bfbf5df4db62ee8af52f",
    "gfx950_conv_wgrad_aot_fold_bf16_801428a901490914a0b1779fcad82c4d3dd991de",
    "gfx950_conv_wgrad_aot_fold_bf16_8381214693a0bb0b9cde0936052823cd6aebc286",
    "gfx950_conv_wgrad_aot_fold_bf16_945853360ccee1f5b760bbd391a683b67449d8a7",
    "gfx950_conv_wgrad_aot_fold_bf16_9bc84993c2c4a7531f8af60441eab7a278b62498",
    "gfx950_conv_wgrad_aot_fold_bf16_b0b72bea623801cb0c7802742cd0dd532dfb1c48",
    "gfx950_conv_wgrad_aot_fold_bf16_f4aa65333ce88819e732f1476a56538e3ba5c4ae",
    "gfx950_conv_wgrad_aot_fold_fp16_1a9f2348e99701886df08ad15b3f5fadee81099d",
    "gfx950_conv_wgrad_aot_fold_fp16_5b87cf94e36bc45f4e6e1b7e670f82a1a40f6b01",
    "gfx950_conv_wgrad_aot_fold_fp16_5d8860d5ffc55980dd17f6e685d9280f14d9d72e",
    "gfx950_conv_wgrad_aot_fold_fp16_5ea7083496c956cca9b00f3039cad6b438e35ab6",
    "gfx950_conv_wgrad_aot_fold_fp16_79da9c2a04f8f24f2cddc45a9c7dc372780aab53",
    "gfx950_conv_wgrad_aot_fold_fp16_a174e3539d642ef9bace9aaf523a9d093d335c10",
    "gfx950_conv_wgrad_aot_fold_fp16_a9f3357a012ce596b11f9aaab02345c1f4b1aeaa",
    "gfx950_conv_wgrad_aot_fold_fp16_e1386176a3a81ddc3e751ce389e8aa4afee6ec36",
    "gfx950_conv_wgrad_aot_fp16_022c1c7610e518f471f7b76c382c4498291089fe",
    "gfx950_conv_wgrad_aot_fp16_0872d133b213a080846b0d288efbc72ca30d2a92",
    "gfx950_conv_wgrad_aot_fp16_0a99ef1640a62ee85e74c753def08a8ad9a8715d",
    "gfx950_conv_wgrad_aot_fp16_0afb04e207c5e8ff73ab163e700c30e61224807e",
    "gfx950_conv_wgrad_aot_fp16_1131534ddd4d963ed5dd3d68139d2919ea4b411c",
    "gfx950_conv_wgrad_aot_fp16_126535cd4c60c9a20d361cce8e810d0450bdb601",
    "gfx950_conv_wgrad_aot_fp16_136b0358d82e67cfa74b3b078dc6b476793e85ca",
    "gfx950_conv_wgrad_aot_fp16_184eb24e5ec10fd7ac4a2dd6f5d682f19e53acb9",
    "gfx950_conv_wgrad_aot_fp16_19f229302c09b60a72560caa1ef5b562cc634838",
    "gfx950_conv_wgrad_aot_fp16_1abed90e1f0a7067ed005c4e9d2402f259799996",
    "gfx950_conv_wgrad_aot_fp16_1da8f217aef51c0bffdaf842f071073dfd2fbac8",
    "gfx950_conv_wgrad_aot_fp16_1ec1dccec3ce4483268dd37bca85d12e563ef2af",
    "gfx950_conv_wgrad_aot_fp16_1fba55f0badb48c454c8e02ec8f509e7e9e8ea0d",
    "gfx950_conv_wgrad_aot_fp16_23353ede614b9f39708c72e963b1ed5b900b8016",
    "gfx950_conv_wgrad_aot_fp16_27423be39ff79ade32eb1e5060030d75052f3ceb",
    "gfx950_conv_wgrad_aot_fp16_2d158b4c117b1f9b2264ad6d2f8dc14e05551eec",
    "gfx950_conv_wgrad_aot_fp16_306f8637634e47c0cb3629d6fe07e00c48a89f62",
    "gfx950_conv_wgrad_aot_fp16_345019131a79cc72ef5be4792e44dca0218e787c",
    "gfx950_conv_wgrad_aot_fp16_3611753eb4053cefbb3e33cebceffb6d2f5e4498",
    "gfx950_conv_wgrad_aot_fp16_39cbaf422ea83110b1726c8c3ca288ba53e3faa6",
    "gfx950_conv_wgrad_aot_fp16_3b0bae8aaf9d403eee28b94e6026d70f78bd8e8f",
    "gfx950_conv_wgrad_aot_fp16_3b108be8601b174db49b4a0b04cf8dc413747b79",
    "gfx950_conv_wgrad_aot_fp16_3ca2082c391d2e0e17e09bf372bacacfe70bd82f",
    "gfx950_conv_wgrad_aot_fp16_427623201d01c0e528b8fadfe70d6c65d93afc88",
    "gfx950_conv_wgrad_aot_fp16_436056b1c04eb108199eb00b46131ea42a606bc9",
    "gfx950_conv_wgrad_aot_fp16_46292099e19e7a583557a80c3b7c5a10a4aad1c2",
    "gfx950_conv_wgrad_aot_fp16_49a5af8af179b6d7d8635fe84723b80e96d1900c",
    "gfx950_conv_wgrad_aot_fp16_4b6bef4ca9a5133568b761837f2402973462caf0",
    "gfx950_conv_wgrad_aot_fp16_4bf9dfcf1f848f72e65290dcc116ef361ab5a7c5",
    "gfx950_conv_wgrad_aot_fp16_4fa474c097758a2fe1e739407ef81275561f1168",
    "gfx950_conv_wgrad_aot_fp16_52334cb0c975685ee1aa3d2887f6604354e07f3b",
    "gfx950_conv_wgrad_aot_fp16_57340440af26d9f32e01df945efc5c7ac5f0ac48",
    "gfx950_conv_wgrad_aot_fp16_5afb1aa9d6c7bc658383bd2a4bfe82c12ce10033",
    "gfx950_conv_wgrad_aot_fp16_5e0173160657315bbd6948a66e5edc52035caf04",
    "gfx950_conv_wgrad_aot_fp16_6136a7926d90fd41662403179d57134b1d44d426",
    "gfx950_conv_wgrad_aot_fp16_645e5580ed8f20b43d6358e4a682ac976036d83b",
    "gfx950_conv_wgrad_aot_fp16_65c69059ec681472ecaa5b2e1ccc98b644f4f797",
    "gfx950_conv_wgrad_aot_fp16_696b87581bedab08b41202baedc9e9fa1d6713de",
    "gfx950_conv_wgrad_aot_fp16_6c4e74f6a9c74b9c42ab4439b960e41d403bb336",
    "gfx950_conv_wgrad_aot_fp16_6cdeb09d6927f6687b7692f2d3026fb8c9c84d81",
    "gfx950_conv_wgrad_aot_fp16_6dee37d12b3ffdbfe79dd1f9aa2ce34906cd6238",
    "gfx950_conv_wgrad_aot_fp16_7787cb85923f58a397ca96978f2c9ace29311f12",
    "gfx950_conv_wgrad_aot_fp16_792e7912d2ec127d1f0dd52643ceb137e9e2eb56",
    "gfx950_conv_wgrad_aot_fp16_793ff383393709b18ef6d84f0815b6b30f6f595f",
    "gfx950_conv_wgrad_aot_fp16_7a86b71e08c7cd89bdfcca13fb61e740d5415d4a",
    "gfx950_conv_wgrad_aot_fp16_7b3ad344b5150c091443fc8f4732639f351b95ab",
    "gfx950_conv_wgrad_aot_fp16_7bbb1becda7ae67e2032128e3f8cbecb0403c0e8",
    "gfx950_conv_wgrad_aot_fp16_7c02710f3300d0a12f23b8a572d8b612ca4a7b0c",
    "gfx950_conv_wgrad_aot_fp16_7e1732ea2bd5f76927d84ed0d0fcd83275fdf820",
    "gfx950_conv_wgrad_aot_fp16_8171a01949513962faf7216745fc0c7939f63f82",
    "gfx950_conv_wgrad_aot_fp16_8389966c535e223cf35fb6838d84ae5bc3bd2309",
    "gfx950_conv_wgrad_aot_fp16_872496f5c2814fc9493e4ad99a91b4077e9840f2",
    "gfx950_conv_wgrad_aot_fp16_873ff43049d5b03f745def26f1c3502c640e96c8",
    "gfx950_conv_wgrad_aot_fp16_87f56efd32f889e91ec659d9a2a79fb53cd12e67",
    "gfx950_conv_wgrad_aot_fp16_89820c3b133ff4ff63d2ad86ab0a64850b6891f1",
    "gfx950_conv_wgrad_aot_fp16_8a9b397e6a8465120add67bd083f4e8e7a5b299b",
    "gfx950_conv_wgrad_aot_fp16_8db582635c02987ed340eb476ddb53322f28cd72",
    "gfx950_conv_wgrad_aot_fp16_8f253e9adc5aa7127681e0e9fb907ac6313c96aa",
    "gfx950_conv_wgrad_aot_fp16_8f95e8d07c09b4dc63ae96bdb6ee2309a62db45e",
    "gfx950_conv_wgrad_aot_fp16_91bbb9d6fb11942c0a805d27414b0ab5fa886775",
    "gfx950_conv_wgrad_aot_fp16_91ca2ac76153e2b27bc19b05058d48a876dc00e5",
    "gfx950_conv_wgrad_aot_fp16_9579f7237c42c40fcca240992242ae73b7f70f32",
    "gfx950_conv_wgrad_aot_fp16_96a7fe96e1f2a55d35f753df2d81a27e8f47887e",
    "gfx950_conv_wgrad_aot_fp16_9a0112945d82e995d741efc2ddeb58a5a6742b5c",
    "gfx950_conv_wgrad_aot_fp16_9c67d594142d7df8a5c1e6e0800a18ca1c532561",
    "gfx950_conv_wgrad_aot_fp16_9f84b1ad2557298249cb8e0c30444377f9919d06",
    "gfx950_conv_wgrad_aot_fp16_a35fbe300df3bf1e58e0dccd36db41f05e63d75c",
    "gfx950_conv_wgrad_aot_fp16_a57c755e922bc91284575d14c1059c1cc533edee",
    "gfx950_conv_wgrad_aot_fp16_a6e4266780c650f7159b066ba6f771b9fe549615",
    "gfx950_conv_wgrad_aot_fp16_a71b8cfda5ef47990837808c5e0c899b7b8d50c5",
    "gfx950_conv_wgrad_aot_fp16_a74f739f27636f3e404d057e4efff6b496024ee8",
    "gfx950_conv_wgrad_aot_fp16_a7eab88b1eaf9a22117bee4abd32c633ba455061",
    "gfx950_conv_wgrad_aot_fp16_a99b8101fd5cfe2f3324a1f837e2723d2ed3b595",
    "gfx950_conv_wgrad_aot_fp16_aa7e2276948425690e99900c90a8d25293fdce9b",
    "gfx950_conv_wgrad_aot_fp16_ada185e1b25be6a018499f04a401a3003727d5bb",
    "gfx950_conv_wgrad_aot_fp16_ae42280b6410a5a3f4e763273bbe0552a243c30a",
    "gfx950_conv_wgrad_aot_fp16_b0c0c01793708af0443501856b5ce9e4e29bb7df",
    "gfx950_conv_wgrad_aot_fp16_b30463220b2e2c9aa33f1e3336d53b1721136e3c",
    "gfx950_conv_wgrad_aot_fp16_b5ae20e310df9cb9afe73bdf74d8b8e8d02faed0",
    "gfx950_conv_wgrad_aot_fp16_bf7604cf026bcc4d769058edbb4eecfeedb0c3e2",
    "gfx950_conv_wgrad_aot_fp16_c3588f9f64cbb5806c1b97fa81cd6cf1ab443cea",
    "gfx950_conv_wgrad_aot_fp16_c4e0f7099072703586f7f7535654659f2456de3e",
    "gfx950_conv_wgrad_aot_fp16_c5341e019a7c30dd9d638ebe0a0acba9da11e58a",
    "gfx950_conv_wgrad_aot_fp16_c867414ee01e5821f8e69dd3b1965ea235f528e9",
    "gfx950_conv_wgrad_aot_fp16_c8717aa5e690d41411cbe8b7ff549dfa612041dc",
    "gfx950_conv_wgrad_aot_fp16_ca4ce41247e5ce54f53c5ace02f0a2a3971df704",
    "gfx950_conv_wgrad_aot_fp16_cbbffb84d578e95c4258db02a123d51995fe1d5b",
    "gfx950_conv_wgrad_aot_fp16_cca5ae21724ecda0e72d818a1e0e241106b54dea",
    "gfx950_conv_wgrad_aot_fp16_cd28a76fd059ab6aa7f776805b5186fae914ae95",
    "gfx950_conv_wgrad_aot_fp16_cd68b100b64fb33cbb428818052330e61b9d8cf2",
    "gfx950_conv_wgrad_aot_fp16_cdc2cee2311d215d0a7ac2a76cbc0c8339af609d",
    "gfx950_conv_wgrad_aot_fp16_cf683ba78f630c07ea7ad3fa55ed8c272e2c7af2",
    "gfx950_conv_wgrad_aot_fp16_d240c24e82169b494c13c13c95589800ffa3815b",
    "gfx950_conv_wgrad_aot_fp16_d31132bac1b9a27630a0615a40b663ce51b862bb",
    "gfx950_conv_wgrad_aot_fp16_d5070ffe34c85eae6b0e35e051a94d6ead6c0298",
    "gfx950_conv_wgrad_aot_fp16_d75f3e9d72049312e97252f37ff8f0f6625e180c",
    "gfx950_conv_wgrad_aot_fp16_d828042b3146376215f5f45da8285e36a926af9a",
    "gfx950_conv_wgrad_aot_fp16_e04834815a59bb46eb2f32c7ca2780d80d2ed1a7",
    "gfx950_conv_wgrad_aot_fp16_e51a5a6dfa2afab9b5e15bf080538532e8c0735a",
    "gfx950_conv_wgrad_aot_fp16_ed8245200161594b4a1433c68fa37326e0d8ae2d",
    "gfx950_conv_wgrad_aot_fp16_f300c498be31eae3e2b4599e5ddf60858ec6dd59",
    "gfx950_conv_wgrad_aot_fp16_f30cd9ad37bdb7a26765cbc7335bfd71535b8fab",
    "gfx950_conv_wgrad_aot_fp16_f8510292c9fc8f05ff0a8b6fd324b6d073e50dd2",
    "gfx950_conv_wgrad_aot_fp16_f88ffe5cbb783da674f0a73909f28720bae26a22",
    "gfx950_conv_wgrad_aot_fp16_fa01b41ccc8132a39a88a2b7f9f1e2d43c287b61",
    "gfx950_conv_wgrad_aot_fp16_fac83b055ce8b0caee9d76167fdd42823b247bc5",
    "gfx950_conv_wgrad_aot_fp16_fc1869528ecb2bd9785463efff13e35e88e4ff13",
    "gfx950_conv_wgrad_aot_fp16_ff4d7acfce58ec069f4845c870bfeba7efc6ed2e",
    "gfx950_conv_wgrad_aot_fp16_ffb7231f55e4645527fadca1f396ed7e8bffdbef",
    "gfx950_conv_wgrad_aot_fp16_ffdf0d6a6e2016b4ea167c9cd401cb263a175ad3",
    "gfx950_conv_wgrad_aot_fp16_ffed9d9d278db4622cb06b8b88f24b1be80a6398",
    "gfx950_conv_wgrad_aot_gather_bf16_02c1a466930aceea3ea909a22aa6a6e5e1112fa0",
    "gfx950_conv_wgrad_aot_gather_bf16_16c2bd660c93a51dd89da03b37884169ffb5b8e0",
    "gfx950_conv_wgrad_aot_gather_bf16_4d101b0de2f6204e864d950123ce8ffd986957b0",
    "gfx950_conv_wgrad_aot_gather_bf16_50227331abbce83373f4fa545c10ae1c14257a29",
    "gfx950_conv_wgrad_aot_gather_bf16_502fb9a198b8d9181f926bbb78d5a4594e68b4c4",
    "gfx950_conv_wgrad_aot_gather_bf16_653b1704c4b207ffb3873070f7525b39424b54db",
    "gfx950_conv_wgrad_aot_gather_bf16_673b21e34f965fddb052502b5d578f20c1c49533",
    "gfx950_conv_wgrad_aot_gather_bf16_711f17a6f723150556cd071e4242cd1d30df28f6",
    "gfx950_conv_wgrad_aot_gather_bf16_761debac2756fc20232c0f788317305aa1aca579",
    "gfx950_conv_wgrad_aot_gather_bf16_771f13cb1df7adcb465d58e091fc93931073ca19",
    "gfx950_conv_wgrad_aot_gather_bf16_84538d773797036902b5b2910aea5e9dea94c75b",
    "gfx950_conv_wgrad_aot_gather_bf16_8bc3a940f19319f357dc49ab1ae2c0d17c6a50a0",
    "gfx950_conv_wgrad_aot_gather_bf16_a81ff268d2bb60479a186d9d4c820ba3b7776f01",
    "gfx950_conv_wgrad_aot_gather_bf16_afde78eb5dabcbf7232f90b37b062f44d63f22f1",
    "gfx950_conv_wgrad_aot_gather_bf16_b073ba7efad3a13c68f4ad00f66b7c137a4bf5fe",
    "gfx950_conv_wgrad_aot_gather_bf16_b6ab213691b4401ec6b32063ede10750b85201af",
    "gfx950_conv_wgrad_aot_gather_bf16_be06be3a4539a9dbe3a1f4337437d18fd2b6887b",
    "gfx950_conv_wgrad_aot_gather_bf16_bed96e4a9ee47b9ef426aa4132d989ce2a15e91f",
    "gfx950_conv_wgrad_aot_gather_bf16_ca0b57b0b090e8e6a3ef70522bf433b1289c3e85",
    "gfx950_conv_wgrad_aot_gather_bf16_cdfaddd7fc749b2e68bfad93695ea1c878d61ca3",
    "gfx950_conv_wgrad_aot_gather_bf16_cececd53aa6537ed2ddd02c41b730f02895fcd64",
    "gfx950_conv_wgrad_aot_gather_bf16_d243834989d2d21f85e575288d12b078bcdaff83",
    "gfx950_conv_wgrad_aot_gather_bf16_d623ee7e616a473f514d0b2d16d63ed73debdbec",
    "gfx950_conv_wgrad_aot_gather_bf16_d7dafbc3177fda69ff5c88e45e480fd8c61a96de",
    "gfx950_conv_wgrad_aot_gather_bf16_dab47704d11cd0b83f127fcb6d246e7b98b65536",
    "gfx950_conv_wgrad_aot_gather_bf16_fc908b3afc238d4d5da92c1f33a76f582f07f83a",
    "gfx950_conv_wgrad_aot_gather_fp16_0501dd49e4d38ed16f6555e08eea97589c604b83",
    "gfx950_conv_wgrad_aot_gather_fp16_0b1e5a0b64f2013c77ec72ef443129beb45be667",
    "gfx950_conv_wgrad_aot_gather_fp16_0f5572a0a0596bb5fd890a7a0cfbd06d91c54ca1",
    "gfx950_conv_wgrad_aot_gather_fp16_1c074f6cd4f6fae7b698fd834918e0c75ff12b8e",
    "gfx950_conv_wgrad_aot_gather_fp16_1db06db4de44a9b95ad5ed4bcf6086663e0e468d",
    "gfx950_conv_wgrad_aot_gather_fp16_2b2aa0fac1ff76e768d197508dbbdec49bcc7faf",
    "gfx950_conv_wgrad_aot_gather_fp16_2e19e581b79a348ba0faec82d56e6242f32476ab",
    "gfx950_conv_wgrad_aot_gather_fp16_4decea70c844ee313906aa2c76a27ce1f461f708",
    "gfx950_conv_wgrad_aot_gather_fp16_51f44578cd0a60396af00574a345fd05fdfb3e49",
    "gfx950_conv_wgrad_aot_gather_fp16_59f1762423d86f7cb6689941e05d0b4bf7d48962",
    "gfx950_conv_wgrad_aot_gather_fp16_605611e82cb951bb6682fc369d52cf6a3686453d",
    "gfx950_conv_wgrad_aot_gather_fp16_6b0185751c85ddfbaa47bd0a337e7344ed21d29f",
    "gfx950_conv_wgrad_aot_gather_fp16_6ecf86ea74d0a7b7a062adc48506363eed98cad4",
    "gfx950_conv_wgrad_aot_gather_fp16_8394d0eeb91cd5bb4edc46e42fa563718f0d7605",
    "gfx950_conv_wgrad_aot_gather_fp16_8d4260b8a311d85f69cdf52b58b264b5b5819dd1",
    "gfx950_conv_wgrad_aot_gather_fp16_90469ac5cc09ac058e53f5ef7070ebb93fd852f5",
    "gfx950_conv_wgrad_aot_gather_fp16_9baa6e5941538bde6fc45c428f4bd0c7d6cdecef",
    "gfx950_conv_wgrad_aot_gather_fp16_bad7b2f7d197aff2296a4c60d5b3852699d5ed07",
    "gfx950_conv_wgrad_aot_gather_fp16_bdd9a96ada355ff05b615e85b92f241ad3be81a7",
    "gfx950_conv_wgrad_aot_gather_fp16_ce4c2ccd981b19f0179e5927da01e7de6a28bc0e",
    "gfx950_conv_wgrad_aot_gather_fp16_cf00fa669e1d88d86b1a62cbb9f1235e124bd450",
    "gfx950_conv_wgrad_aot_gather_fp16_db9c0b4586ce8d4158fa1842240aa93551777477",
    "gfx950_conv_wgrad_aot_gather_fp16_dfa0528f3fda579426d327077cafc74d0426b15b",
    "gfx950_conv_wgrad_aot_gather_fp16_e14a4f32ff1d32c245c1e528ad60c6b5e11f92ad",
    "gfx950_conv_wgrad_aot_gather_fp16_f2fce11962b58620424ed8eb789113cdda921b14",
    "gfx950_conv_wgrad_aot_gather_fp16_fd099c0a33a468bb08b45706ddd239348422b93d",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_08bbfbfc8dfb9950c1f1f69dac97d70d828ca12b",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_22fa0dd3c1f50c04eef3b16bf1567f581ab7e151",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_379c76b577d71687c54ffccd601f985b2a4e3b19",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_4041b868e107af9ebf582ce2ece06b50d4da0496",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_5af7f91f3ea8acd0815a45cfd0142b28c4c6992f",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_71358eca0bd3ffbeb3eacbbcaa347fc94538bd6f",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_7f290d08a18a9a59b7e213504a68ed9eabc77211",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_9d8f1fcdb24663edf94cb582fe21a72c41005b46",
    "gfx950_conv_wgrad_aot_grouped_mfma_bf16_c2fa02aca94294fb3e7b8a07471cbad22e5d774b",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_16bdca3a38e38f717c0b95c28838420d1c44fdd7",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_29cf4b00565fd9bb8bbe3e93feb808ec55dc2d7c",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_34b5d9f56db1ecfdaa680a54a167a72616bd4234",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_6367fea052950ceac8f5db742e18e50d8760bbca",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_aaaa8cd3b64bdbc89fe2f33345757bd69434a91e",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_b9012c13d52291696fd2ade1973744768839b2d6",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_cf3990dac69c1c24da09aac1a84bcb79b4c12d2f",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_d23fd143d27d62fd3aed67bc827f6976a25a49ac",
    "gfx950_conv_wgrad_aot_grouped_mfma_fp16_eb55ec237cad33c769a4e47dbc05e02c37b1602d",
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
    "gfx950_conv_wgrad_aot_reduce_bf16_be4f85b538e1a8f75468ad848c095c58aab97244",
    "gfx950_conv_wgrad_aot_reduce_bf16_ce3afc2aae68ff1f6237d0352ff622f607cf664a",
    "gfx950_conv_wgrad_aot_reduce_fp16_d4130966ee0eec7ccf4c767849aff707c6f07840",
    "gfx950_conv_wgrad_aot_reduce_fp16_e2dae08d93aae9454606f74f265c3dd050131d68",
    "gfx950_conv_wgrad_aot_tiled_bf16_08596a7bd4a9573b6f52ff463dc6ac3477bd65ab",
    "gfx950_conv_wgrad_aot_tiled_bf16_130deac07af5be5b56aec07fd4216c8c631918f5",
    "gfx950_conv_wgrad_aot_tiled_bf16_163f8af78276a575be875f68171f8caed9470d4a",
    "gfx950_conv_wgrad_aot_tiled_bf16_1d0020e5a4d13660329cc9efa4e6b7ab73d83baa",
    "gfx950_conv_wgrad_aot_tiled_bf16_250a8877c1851957023968b23d2b9e39695494f3",
    "gfx950_conv_wgrad_aot_tiled_bf16_341c62d2298a76b5a4c59f30e86fe6ed5819f899",
    "gfx950_conv_wgrad_aot_tiled_bf16_3d6f3957e8a7b441b86a2b581f055a0e22d7afd4",
    "gfx950_conv_wgrad_aot_tiled_bf16_421a4ae242f4b9b0c78d53837c6a5815ba283439",
    "gfx950_conv_wgrad_aot_tiled_bf16_421e545e39520658ae4d5fbd09a08d2b955d74b6",
    "gfx950_conv_wgrad_aot_tiled_bf16_4478c8d639d51b134f671434b0d3c7d4a80ddeca",
    "gfx950_conv_wgrad_aot_tiled_bf16_4576ac0ae7ca045cd21f44aa04fce173c918e579",
    "gfx950_conv_wgrad_aot_tiled_bf16_48badf86bdd36485b5c0b68d0fa04bff8dc7da67",
    "gfx950_conv_wgrad_aot_tiled_bf16_593b2b973832a34089eb9508c8956d72d9270da4",
    "gfx950_conv_wgrad_aot_tiled_bf16_66235e37c56b409c112b45652e8108ac01451a68",
    "gfx950_conv_wgrad_aot_tiled_bf16_68df168200b383bd21c73932cf29d4e90c8538ae",
    "gfx950_conv_wgrad_aot_tiled_bf16_6cea218508ded78e20e5744756a501ccd33c8ead",
    "gfx950_conv_wgrad_aot_tiled_bf16_75e77773f372205341374df6ccf70f4de6e6a5cb",
    "gfx950_conv_wgrad_aot_tiled_bf16_7845513acc0ea4ec3bf0579a35de6b5fd7be8cb7",
    "gfx950_conv_wgrad_aot_tiled_bf16_804b7272c9a200df36f402eb75be997180e989ed",
    "gfx950_conv_wgrad_aot_tiled_bf16_810c3b2ee610d4ce3c16fb7833ad7629ca8ca281",
    "gfx950_conv_wgrad_aot_tiled_bf16_8115cbecaf1c9dbd13d8d05bc74fe52173c6b2d3",
    "gfx950_conv_wgrad_aot_tiled_bf16_836ee04f9a3fb7f7b144fd32f0a5470f75d49374",
    "gfx950_conv_wgrad_aot_tiled_bf16_857660462494517ba918be4bfac3fbbb04cc659d",
    "gfx950_conv_wgrad_aot_tiled_bf16_8661b50b98608c483895b77c912af134b69c68d5",
    "gfx950_conv_wgrad_aot_tiled_bf16_9881f9624f54e0156c70b924c179b3883e538d01",
    "gfx950_conv_wgrad_aot_tiled_bf16_a974633e2f0924dfa21e96c95e97bd1a9d8967e1",
    "gfx950_conv_wgrad_aot_tiled_bf16_b74d85ab4116f44a521fbca49352450a07d1ce58",
    "gfx950_conv_wgrad_aot_tiled_bf16_ba654c5901e1d9823fcddd4feff55bcee90241f1",
    "gfx950_conv_wgrad_aot_tiled_bf16_d088681a2947b363286a2b7dbc701c77c98c5e88",
    "gfx950_conv_wgrad_aot_tiled_bf16_d4f70d978e57c5c8ab3b5b30e564ad7a1214c225",
    "gfx950_conv_wgrad_aot_tiled_bf16_d508b4c856469e36390c4f24d2096466341ab4c4",
    "gfx950_conv_wgrad_aot_tiled_bf16_e1941ef6a8c0f6ecacce8820a05a05c7d961f795",
    "gfx950_conv_wgrad_aot_tiled_bf16_e653d4c0d0e184d38c6522a8ea4ae373432e6130",
    "gfx950_conv_wgrad_aot_tiled_bf16_e855703b60e7e01df74b8e50c0623e5f659a8255",
    "gfx950_conv_wgrad_aot_tiled_bf16_e899c705f44f6274f61dab1cd813c3814b6014db",
    "gfx950_conv_wgrad_aot_tiled_bf16_f4b45a0b6b3a8b049333d9d204faad0a53b8e602",
    "gfx950_conv_wgrad_aot_tiled_bf16_f9c0cba9ae12539655f4d5a65d330ac6a5dac72a",
    "gfx950_conv_wgrad_aot_tiled_bf16_fc7d94e8de58eeed54747b2a3e421ae0afd3d895",
    "gfx950_conv_wgrad_aot_tiled_fp16_096bed48440dc5cc2ca35368c78f5eff3faf67ee",
    "gfx950_conv_wgrad_aot_tiled_fp16_0c7fef8186464f616f472e6a34bd13205903a5a1",
    "gfx950_conv_wgrad_aot_tiled_fp16_0f07e966a97d1bdb53304722a1c9faab57aa0d37",
    "gfx950_conv_wgrad_aot_tiled_fp16_224f862ae8bd2aa844dc2d27ce0f9d1e122d56fd",
    "gfx950_conv_wgrad_aot_tiled_fp16_23f2f48aaff5e0acf53f7d6f231f59af52ae8ce6",
    "gfx950_conv_wgrad_aot_tiled_fp16_2fe231cf8a7ba3aaf45e633837970988d6498874",
    "gfx950_conv_wgrad_aot_tiled_fp16_4599066ac112d590b1bff94de622f562ded2a093",
    "gfx950_conv_wgrad_aot_tiled_fp16_4e56640a770b18cdd2c55c3d77ec342e67700050",
    "gfx950_conv_wgrad_aot_tiled_fp16_65477f217f6c6b267ce12ce6232ba476398e8c50",
    "gfx950_conv_wgrad_aot_tiled_fp16_6b064afd308232286e98d94e58c93e1c32c3124b",
    "gfx950_conv_wgrad_aot_tiled_fp16_71a038ccd4cfcd646e5c246f119e8ffae4b9bfb2",
    "gfx950_conv_wgrad_aot_tiled_fp16_71c4970c74c2e2a94e7bbeb1c08daf82af56e7b0",
    "gfx950_conv_wgrad_aot_tiled_fp16_80475ff27eba657087f02f464e369374a7f6d68d",
    "gfx950_conv_wgrad_aot_tiled_fp16_83975078bb0ea1c8d4d22620e816f1ecacacbab8",
    "gfx950_conv_wgrad_aot_tiled_fp16_869a7b8676b70c003387746852961125bea38269",
    "gfx950_conv_wgrad_aot_tiled_fp16_888123ee581716d9b55697e0c5c43328ba0c3073",
    "gfx950_conv_wgrad_aot_tiled_fp16_8b1981a86668aaa23d05675be0de77600593cd56",
    "gfx950_conv_wgrad_aot_tiled_fp16_8e76aec6e85ba5970a77806fad46a53005915ee4",
    "gfx950_conv_wgrad_aot_tiled_fp16_979125fadadb1fc56fd010aaaf222e9e25123d83",
    "gfx950_conv_wgrad_aot_tiled_fp16_9d7a016f915eedef56479b2fc1455fdbdf6e2f80",
    "gfx950_conv_wgrad_aot_tiled_fp16_9e7af0d3d3417172dc6d5f3c2e7cfd1e607d9147",
    "gfx950_conv_wgrad_aot_tiled_fp16_a59ecf8cdaac72aa5cad2c0b92451401257530c5",
    "gfx950_conv_wgrad_aot_tiled_fp16_b00e0909dbd2ad2fb5f164ac7da0a770953d93af",
    "gfx950_conv_wgrad_aot_tiled_fp16_b2083b24470884d1b853bb7dc54ec709985ded2a",
    "gfx950_conv_wgrad_aot_tiled_fp16_b2168f7f80a39a1d95f4c9bae00cb606ee789f86",
    "gfx950_conv_wgrad_aot_tiled_fp16_b64bc80a3dee0a45443263485ddf10e7e00c1a6f",
    "gfx950_conv_wgrad_aot_tiled_fp16_b70ca7fe9ea9b1aab51e8ff511308803fd5805e9",
    "gfx950_conv_wgrad_aot_tiled_fp16_b921922fa919fe5b9f7d17b3fd1da922db1d7702",
    "gfx950_conv_wgrad_aot_tiled_fp16_bfd18c8ccadfc610f80f49a5cd02d90ece038824",
    "gfx950_conv_wgrad_aot_tiled_fp16_c9ec28f8cf69eb69d05eccc1e427034e2fa1170e",
    "gfx950_conv_wgrad_aot_tiled_fp16_d30076730c1c50fac5b794a548683d44f18db02c",
    "gfx950_conv_wgrad_aot_tiled_fp16_d4250d9e9090e3cf77ead9d48da27627420c9e71",
    "gfx950_conv_wgrad_aot_tiled_fp16_d4856467904905e21380ca449b6408755bda72be",
    "gfx950_conv_wgrad_aot_tiled_fp16_dbbf4cdf0af75c8095dfb3fc5ab0077fc115703c",
    "gfx950_conv_wgrad_aot_tiled_fp16_e72805e3bd96c216762952030fb893d360cfbed1",
    "gfx950_conv_wgrad_aot_tiled_fp16_e813c3e4ba2108c01638cffb0699882407b188d2",
    "gfx950_conv_wgrad_aot_tiled_fp16_f474683f57c453b5eff721ae52aab477dc7aa8a2",
    "gfx950_conv_wgrad_aot_tiled_fp16_f49a49f56642cddf7e019570d9ed71791c91e4a1",
    "gfx950_conv_wgrad_aot_3d_bf16_9d327e9d271759e9affd",
    "gfx950_conv_wgrad_aot_3d_bf16_a140a084ee1f5cbe9792",
    "gfx950_conv_wgrad_aot_3d_bf16_b9b7da6607e958a3befa",
    "gfx950_conv_wgrad_aot_3d_bf16_d65807d0b7d45d039487",
    "gfx950_conv_wgrad_aot_3d_bf16_e425802f977353a58d89",
    "gfx950_conv_wgrad_aot_3d_bf16_ed61229b833259f09017",
    "gfx950_conv_wgrad_aot_3d_bf16_f9f25aa1d1645a6cabfd",
    "gfx950_conv_wgrad_aot_3d_grouped_0a34f36393d853868949",
    "gfx950_conv_wgrad_aot_3d_grouped_50a441cb0b265deb90e7",
    "gfx950_conv_wgrad_aot_3d_grouped_62271314283a51b79340",
    "gfx950_conv_wgrad_aot_3d_grouped_91531e1cbd9d59e8b484",
    "gfx950_conv_wgrad_aot_3d_grouped_9b66777b67a052848eea",
    "gfx950_conv_wgrad_aot_3d_grouped_ae4f60fbd86856d5b03d",
    "gfx950_conv_wgrad_aot_3d_grouped_afb64e1f48f1525280e4",
    "gfx950_conv_wgrad_aot_3d_grouped_d1f491cee0ae5094b90e",
    "gfx950_conv_wgrad_aot_3d_grouped_ec1f83ed9a155b3c8768",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t16x16x16_b2x1x4_pl2",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t16x16x32_b2x2x4_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t8x8x8_b1x1x4_pl2",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t4x8x8_b1x1x4_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t8x16x16_b1x1x4_pl2_sz",
    "gfx950_conv_wgrad_aot_ncdhw_gather3d",
    "gfx950_conv_wgrad_aot_ncdhw_planes3d",
    "gfx950_conv_wgrad_aot_3d_bf16_4f7d2be64d6c53798e09",
    "gfx950_conv_wgrad_aot_3d_bf16_b81a47134aa45cde9769",
    "gfx950_conv_wgrad_aot_3d_bf16_c810f3b2dc8f5d72bc7a",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c16_s1_r1x7_p1_w3_sp0",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c16_s1_r1x7_p8_w9_sp0",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c16_s2_r1x7_p4_w9_sp0",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c32_s1_r1x4_p1_w5_sp0",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c32_s2_r1x4_p4_w9_sp0",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c4_s1_r4x28_p1_w3_sp16",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c8_s1_r2x14_p1_w5_sp8",
    "gfx950_conv_wgrad_aot_conv3d_grp_wgrad_fp16_c8_s2_r2x14_p1_w5_sp8",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t32x128_k16x16_w2x4_a16_pg1_split",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t64x64_k8x8_w2x2_a16_pg2_single",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t42x64_k4x64_w4x2_a32_pg1_single",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t42x64_k4x64_w4x2_a32_pg1_split",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s2x1_t32x32_k2x64_w2x2_a16_pg1_single",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s2x1_t32x64_k2x112_w2x2_a16_pg1_split",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s1x1_t16x64_k8x8_w2x2_a16_pg1_single",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s2x2_t14x128_k4x16_w2x4_a32_pg1_split",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t16x16x32_b2x1x4_pl1_sz_pf",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t2x4x16_b1x1x4_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t4x4x8_b1x1x4_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t4x8x8_b1x1x4_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s1x1x1_p1x1x1_t8x16x16_b2x1x8_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t4x16x16_b1x1x8_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t4x4x8_b1x1x4_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_dw_wgrad_fp16_f3x3x3_s2x2x2_p1x1x1_t8x8x8_b1x1x8_pl2_sz",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f1x1_s2x2_t32x96_k8x16_w2x2_a16_pg2_split_u16b256y4",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t32x32_k4x112_w2x2_a16_pg1_single",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x1_s1x1_t42x64_k4x64_w4x2_a32_pg1_split_u16b256y4",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x3_s2x2_t14x128_k4x32_w8x2_a16_pg1_split_u16b256y4",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f3x7x7_s2x2_t9x64_k8x8_w2x2_a16_pg2_split_u16b256y4",
    "gfx950_conv_wgrad_aot_conv3d_igw_fp16_f7x7_s2x2_t3x32_k8x8_w2x2_a16_pg2_split_u16b256y4",
    "gfx950_conv_wgrad_aot_3d_bf16_0ad94c049a135bbbaa0a",
    "gfx950_conv_wgrad_aot_3d_bf16_14179fad14aa545db0b4",
    "gfx950_conv_wgrad_aot_3d_bf16_50200b13955f59059a4f",
    "gfx950_conv_wgrad_aot_3d_bf16_cfef68f0b1a25fd28ece",
    "gfx950_conv_wgrad_aot_3d_bf16_e6a3af959d915e01a2f7",
    "gfx950_conv_wgrad_aot_3d_bf16_ee6acec6305759b89f8b",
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
