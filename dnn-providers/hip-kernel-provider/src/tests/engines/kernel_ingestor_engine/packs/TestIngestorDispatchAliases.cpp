// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFwdLaunchValues.hpp"
#ifdef HIPDNN_ENGINE_FLYDSL
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#endif
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionDenseLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx950AttentionDenseLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwiseLaunchValues.hpp"

/**
 * @file TestIngestorDispatchAliases.cpp
 * @brief Each pack's dispatch handler answers to the unversioned name its descriptors
 *        carry and to the versioned name a saved plan stores.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::ingestor::DispatchRegistry;

void expectOneHandler(std::string_view unversioned, std::string_view versioned)
{
    const auto* byName = DispatchRegistry<Handle>::tryResolve(std::string(unversioned));
    const auto* byAlias = DispatchRegistry<Handle>::tryResolve(std::string(versioned));

    ASSERT_NE(byName, nullptr) << unversioned << " is not registered";
    EXPECT_EQ(byAlias, byName) << versioned << " does not resolve to the handler of "
                               << unversioned;
}

TEST(TestIngestorDispatchAliases, EachVersionedAliasResolvesToTheSameHandler)
{
    registerNativeIngestorSymbols();

    expectOneHandler("hipkernel.pointwise.dispatch", POINTWISE_DISPATCH_SYMBOL_V1);
    expectOneHandler("hipkernel.conv_fwd.dispatch", CONV_FWD_DISPATCH_SYMBOL_V1);
    expectOneHandler("hipkernel.gfx950_attention_dense.dispatch",
                     GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED);
    expectOneHandler("hipkernel.gfx942_attention_dense.dispatch",
                     GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED);
}

// A superseded contract keeps its own handler, so a plan saved under it still restores
// and launches the arguments its code object takes, not the current contract's: on gfx950
// v1 (eight arguments), v2 (ten) and v3 (fourteen, with a bias), on gfx942 v1 (no strides)
// and v2 (with a bias, no strides).
TEST(TestIngestorDispatchAliases, ASupersededContractKeepsItsOwnHandler)
{
    registerNativeIngestorSymbols();

    for(const auto& [unversioned, superseded] :
        {std::pair<std::string_view, std::string_view>{"hipkernel.gfx950_attention_dense.dispatch",
                                                       GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V1},
         std::pair<std::string_view, std::string_view>{"hipkernel.gfx950_attention_dense.dispatch",
                                                       GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2},
         std::pair<std::string_view, std::string_view>{"hipkernel.gfx950_attention_dense.dispatch",
                                                       GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V3},
         std::pair<std::string_view, std::string_view>{"hipkernel.gfx942_attention_dense.dispatch",
                                                       GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1},
         std::pair<std::string_view, std::string_view>{"hipkernel.gfx942_attention_dense.dispatch",
                                                       GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2}})
    {
        const auto* current = DispatchRegistry<Handle>::tryResolve(std::string(unversioned));
        const auto* legacy = DispatchRegistry<Handle>::tryResolve(std::string(superseded));

        ASSERT_NE(legacy, nullptr) << superseded << " is not registered";
        EXPECT_NE(legacy, current) << superseded << " resolves to the current contract's handler";
    }

    EXPECT_NE(DispatchRegistry<Handle>::tryResolve(
                  std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V1)),
              DispatchRegistry<Handle>::tryResolve(
                  std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2)))
        << "gfx950's v1 and v2 launch different argument lists, so they need their own handlers";
    EXPECT_NE(DispatchRegistry<Handle>::tryResolve(
                  std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V2)),
              DispatchRegistry<Handle>::tryResolve(
                  std::string(GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_V3)))
        << "gfx950's v2 and v3 launch different argument lists, so they need their own handlers";
    EXPECT_NE(DispatchRegistry<Handle>::tryResolve(
                  std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V1)),
              DispatchRegistry<Handle>::tryResolve(
                  std::string(GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_V2)))
        << "gfx942's v1 and v2 launch different argument lists, so they need their own handlers";
}

// The catalog's handler saves a bias plan under the strided bias contract, and a plan may be
// saved only under a name registered to the handler that saves it, so that name resolves to
// the current handler.
TEST(TestIngestorDispatchAliases, TheBiasContractIsServedByTheCurrentHandler)
{
    registerNativeIngestorSymbols();

    expectOneHandler("hipkernel.gfx950_attention_dense.dispatch",
                     GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED_BIAS);
    expectOneHandler("hipkernel.gfx942_attention_dense.dispatch",
                     GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_STRIDED_BIAS);
}

// No dense engine answers to a version it never defined: the next number past each
// engine's strided bias contract.
TEST(TestIngestorDispatchAliases, AttentionDenseHasNoVersionItNeverDefined)
{
    registerNativeIngestorSymbols();

    EXPECT_EQ(DispatchRegistry<Handle>::tryResolve("hipkernel.gfx950_attention_dense.dispatch.v6"),
              nullptr);
    EXPECT_EQ(DispatchRegistry<Handle>::tryResolve("hipkernel.gfx942_attention_dense.dispatch.v5"),
              nullptr);
}

// A dropout plan is saved by the catalog's handler under a dropout contract, so each dropout
// contract's name resolves to that handler.
TEST(TestIngestorDispatchAliases, DenseDropoutContractsResolveToTheCatalogHandler)
{
    registerNativeIngestorSymbols();

    expectOneHandler("hipkernel.gfx950_attention_dense.dispatch",
                     GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_DROPOUT_V1);
    expectOneHandler("hipkernel.gfx950_attention_dense.dispatch",
                     GFX950_ATTENTION_DENSE_DISPATCH_SYMBOL_DROPOUT_MASK_V1);
    expectOneHandler("hipkernel.gfx942_attention_dense.dispatch",
                     GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_DROPOUT_V1);
    expectOneHandler("hipkernel.gfx942_attention_dense.dispatch",
                     GFX942_ATTENTION_DENSE_DISPATCH_SYMBOL_DROPOUT_MASK_V1);
}

#ifdef HIPDNN_ENGINE_FLYDSL
struct FlydslSdpaBwdDispatch
{
    std::string_view unversioned;
    std::string_view versioned;
};

const std::array<FlydslSdpaBwdDispatch, 11> FLYDSL_SDPA_BWD_DISPATCHES = {{
    {"hipkernel.flydsl_sdpa_bwd_split.prep.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V2},
    {"hipkernel.flydsl_sdpa_bwd_split.dkdv.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.dkdv_split_q.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_DKDV_SPLIT_Q_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.dq.dispatch", FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.dq_reduce.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.dq_split_kv.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_DQ_SPLIT_KV_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.dkdv_u2.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_split.dq_u2.dispatch",
     FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_merged.dispatch", FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1},
    {"hipkernel.flydsl_sdpa_bwd_merged_reduce.dispatch",
     FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1},
}};

TEST(TestIngestorDispatchAliases,
     EachFlydslSdpaBwdAliasResolvesToTheHandlerOfItsUnversionedNameAndSavesEveryLaunch)
{
    registerNativeIngestorSymbols();

    for(const auto& [unversioned, versioned] : FLYDSL_SDPA_BWD_DISPATCHES)
    {
        expectOneHandler(unversioned, versioned);
        const auto* handler = DispatchRegistry<Handle>::tryResolve(std::string(unversioned));
        ASSERT_NE(handler, nullptr) << unversioned;
        EXPECT_TRUE(handler->supportsSaving()) << unversioned;
        EXPECT_TRUE(handler->supportsSavingAllLaunches()) << unversioned;
    }

    const auto* prepSinkV1 = DispatchRegistry<Handle>::tryResolve(
        std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1));
    ASSERT_NE(prepSinkV1, nullptr);
    EXPECT_TRUE(prepSinkV1->supportsSaving());
    EXPECT_TRUE(prepSinkV1->supportsSavingAllLaunches());
}
#endif // HIPDNN_ENGINE_FLYDSL

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
