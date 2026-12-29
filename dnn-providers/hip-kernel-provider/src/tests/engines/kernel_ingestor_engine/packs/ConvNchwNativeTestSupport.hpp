// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// Helpers shared by the forward and dgrad native-NCHW host tests
// (TestGfx950ConvFwdAotNativeNchw.cpp, TestGfx950ConvDgradAotNativeNchw.cpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <set>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "core/Handle.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
#include "tests/engines/kernel_ingestor_engine/packs/ConvAotShippedCatalog.hpp"
#endif

namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native_test
{

/// Expects @p handler to pass the contract checks on @p kernel and fail only at code
/// loading (the descriptor's archive does not exist).
inline void expectReachesCodeLoading(
    const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>& handler,
    const testing::GraphFixture& fixture,
    const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    try
    {
        handler.prepare(fixture.context(), bound, kernel);
        ADD_FAILURE() << "preparation loaded a kernel from a missing archive";
    }
    catch(const std::exception& error)
    {
        const std::string message = error.what();
        EXPECT_EQ(message.find("convolution contract"), std::string::npos) << message;
        EXPECT_EQ(message.find("tensor bindings"), std::string::npos) << message;
    }
}

/// Expects @p handler's prepare to refuse @p kernel on @p bound with each of @p uidTokens
/// (the graph matcher's dY / X / dW uid tokens) in turn bound to another tensor's uid:
/// the handler launches only the graph matcher's own bindings.
inline void expectBindingRefusals(
    const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>& handler,
    const testing::GraphFixture& fixture,
    const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
    const std::set<std::string>& uidTokens)
{
    for(const auto& token : uidTokens)
    {
        SCOPED_TRACE(token);
        const auto found = bound.find(token);
        ASSERT_NE(found, bound.end()) << "the graph matcher binds no " << token;
        ASSERT_NE(std::get_if<int64_t>(&found->second), nullptr);
        auto rebound = bound;
        rebound[token] = std::get<int64_t>(found->second) + 1000;
        try
        {
            handler.prepare(fixture.context(), rebound, kernel);
            ADD_FAILURE() << "prepare accepted bindings other than the graph matcher's";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            EXPECT_NE(std::string(error.what()).find("tensor bindings"), std::string::npos)
                << error.what();
        }
    }
}

/// Expects @p handler's prepare to refuse @p kernel with a convolution-contract error.
inline void expectContractRefusal(
    const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>& handler,
    const testing::GraphFixture& fixture,
    const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    try
    {
        handler.prepare(fixture.context(), bound, kernel);
        ADD_FAILURE() << "prepare accepted a kernel its workspace query refused";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("convolution contract"), std::string::npos)
            << error.what();
    }
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
/// Whether @p metadata is a native-NCHW instance's (layout NCHW, kernel_family 2,
/// direct_variant "none"; the NCHW transposes name a variant of their own).
inline bool isNativeNchw(const hipdnn_plugin_sdk::ingestor::MetadataValues& metadata)
{
    const auto text = [&](const char* field) {
        const auto found = metadata.find(field);
        const auto* value
            = found == metadata.end() ? nullptr : std::get_if<std::string>(&found->second);
        return value == nullptr ? std::string() : *value;
    };
    const auto family = metadata.find("kernel_family");
    return text("layout") == "NCHW" && text("direct_variant") == "none" && family != metadata.end()
           && std::get_if<int64_t>(&family->second) != nullptr
           && std::get<int64_t>(family->second) == 2;
}

/// Checks every native-NCHW kernel of @p bundle:
///  - its instance_id parses with @p parse (the engine's own label parser) and states the
///    kernel's dtype and @p arch, so the engine does not silently skip a shipped kernel;
///  - a label starting with a prefix of @p recipes (pw: / dpw:) packages that recipe's
///    launches in a pack of its dispatch;
///  - another label that splits C packages "conv" and "reduce" in a pack of @p splitDispatch;
///    every other one is a single launch in a pack of @p singleDispatch.
struct RecipeRoute
{
    std::string_view prefix;
    std::set<std::string> launches;
    std::string_view dispatch;
};

template <class Parse>
void expectShippedNativeKernelsParseAndRoute(const conv_aot_shipped_catalog::ShippedCatalog& bundle,
                                             std::string_view arch,
                                             std::string_view singleDispatch,
                                             std::string_view splitDispatch,
                                             const std::vector<RecipeRoute>& recipes,
                                             Parse parse)
{
    size_t split = 0;
    size_t single = 0;
    std::vector<size_t> recipeCounts(recipes.size(), 0);
    for(const auto& kernel : bundle.kernels)
    {
        if(!isNativeNchw(kernel.metadata))
        {
            continue;
        }
        const auto& label = std::get<std::string>(kernel.metadata.at("instance_id"));
        const auto& dtype = std::get<std::string>(kernel.metadata.at("dtype"));
        const auto instance = parse(label);
        if(!instance)
        {
            ADD_FAILURE() << "the engine's label parser rejects shipped " << label;
        }
        else
        {
            EXPECT_EQ(instance->label.dtype, dtype) << label;
            EXPECT_EQ(instance->label.arch, arch) << label;
        }
        const auto recipe = std::find_if(recipes.begin(), recipes.end(), [&](const auto& route) {
            return label.compare(0, route.prefix.size(), route.prefix) == 0;
        });
        if(recipe != recipes.end())
        {
            ++recipeCounts[static_cast<size_t>(recipe - recipes.begin())];
            EXPECT_EQ(kernel.launches, recipe->launches) << kernel.name;
            EXPECT_EQ(kernel.dispatchSymbol, recipe->dispatch) << kernel.name;
        }
        else if(label.find("-split_c=") != std::string::npos)
        {
            ++split;
            EXPECT_EQ(kernel.launches, (std::set<std::string>{"conv", "reduce"})) << kernel.name;
            EXPECT_EQ(kernel.dispatchSymbol, splitDispatch) << kernel.name;
        }
        else
        {
            ++single;
            EXPECT_TRUE(kernel.launches.empty()) << kernel.name;
            EXPECT_EQ(kernel.dispatchSymbol, singleDispatch) << kernel.name;
        }
    }
    EXPECT_GT(split, 0U);
    EXPECT_GT(single, 0U);
    for(size_t i = 0; i < recipes.size(); ++i)
    {
        EXPECT_GT(recipeCounts[i], 0U) << "no shipped " << recipes[i].prefix << " kernel";
    }
}
#endif

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native_test
