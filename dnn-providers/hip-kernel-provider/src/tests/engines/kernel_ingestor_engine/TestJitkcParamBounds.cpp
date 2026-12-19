// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <jitkc/jitkc.h>
#include <nlohmann/json.hpp>

#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

/**
 * @file TestJitkcParamBounds.cpp
 * @brief The applicability pre-check of checkJitkcMatch(): which conjuncts it reads from a
 *        descriptor, and that it never changes a verdict. Over the conv ports' own descriptors,
 *        sampled knob vectors and a spread of problems, the check with the problem's values
 *        (pre-check first) and without them (the full check alone) accept exactly the same
 *        vectors, and the pre-check is what declines many of the rest. Host only: nothing
 *        compiles.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::MetadataValue;

TEST(TestJitkcParamBounds, ConjunctsComparingAParamWithAKnobALetOrALiteralAreRead)
{
    const nlohmann::json descriptor
        = {{"params",
            {{{"name", "x"}, {"type", "ptr<f32,global>"}},
             {{"name", "C"}, {"type", "i32"}},
             {{"name", "K"}, {"type", "i32"}},
             {{"name", "R"}, {"type", "i32"}},
             {{"name", "x_sn"}, {"type", "i64"}}}},
           {"knobs",
            {{{"name", "r"}, {"values", {1, 3}}},
             {{"name", "kmin"}, {"type", "int"}, {"values", {1, 8}}},
             {{"name", "atom"}, {"type", "enum"}, {"values", {"a", "b"}}}}},
           {"applicability",
            {"R == r && C <= 4",
             "kmin <= K",
             "(K != 7)",
             "C == K",
             "C > 2 || K > 2",
             "atom == \"a\" ? C == 1 : C == 2",
             "ceil_div(C, r) == 1",
             "x_sn < span"}}};
    const auto forms = jitkcParamBoundForms(descriptor.dump());
    const std::vector<std::string> expected
        = {"R == r", "C <= 4", "K >= kmin", "K != 7", "x_sn < span"};
    EXPECT_EQ(forms, expected);
}

/// An empty graph: checkJitkcMatch reads only the device from the context.
class Device
{
public:
    explicit Device(const std::string& arch)
        : _builder(build())
        , _graph(_builder.GetBufferPointer(), _builder.GetSize())
    {
        _properties.gcnArchName = arch;
        _properties.warpSize = 64;
    }

    MatchContext context() const
    {
        return MatchContext{_graph, 0, _properties};
    }

private:
    static flatbuffers::FlatBufferBuilder build()
    {
        flatbuffers::FlatBufferBuilder builder;
        const hipdnn_flatbuffers_sdk::data_objects::GraphT graph;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, &graph));
        return builder;
    }

    flatbuffers::FlatBufferBuilder _builder;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper _graph;
    DeviceProperties _properties;
};

using Values = std::map<std::string, int64_t, std::less<>>;

/// A conv problem's runtime values under the jitkc names, packed channels-last.
Values
    convValues(int64_t n, int64_t c, int64_t k, int64_t g, int64_t hw, int64_t rs, int64_t stride)
{
    const int64_t pad = rs / 2;
    const int64_t out = (hw + 2 * pad - rs) / stride + 1;
    return {{"N", n},
            {"C", c},
            {"K", k},
            {"G", g},
            {"D", 1},
            {"H", hw},
            {"W", hw},
            {"Z", 1},
            {"P", out},
            {"Q", out},
            {"T", 1},
            {"R", rs},
            {"S", rs},
            {"pad_d", 0},
            {"pad_h", pad},
            {"pad_w", pad},
            {"stride_d", 1},
            {"stride_h", stride},
            {"stride_w", stride},
            {"dil_d", 1},
            {"dil_h", 1},
            {"dil_w", 1},
            {"x_sn", hw * hw * c},
            {"x_sc", 1},
            {"x_sd", hw * hw * c},
            {"x_sh", hw * c},
            {"x_sw", c},
            {"w_sk", rs * rs * c / g},
            {"w_sc", 1},
            {"w_sd", rs * rs * c / g},
            {"w_sh", rs * c / g},
            {"w_sw", c / g},
            {"y_sn", out * out * k},
            {"y_sk", 1},
            {"y_sz", out * out * k},
            {"y_sp", out * k},
            {"y_sq", k},
            {"flip", 0},
            {"xcds", 8}};
}

/// Sampled knob vectors of the descriptor at @p path: each knob with a value list takes one of
/// its values (dtype is @p dtype); the rest keep their defaults.
std::vector<std::map<std::string, MetadataValue>>
    sampleKnobs(const std::filesystem::path& path, const std::string& dtype, int count)
{
    std::ifstream in(path);
    const auto descriptor = nlohmann::json::parse(in);
    std::mt19937 rng(7);
    std::vector<std::map<std::string, MetadataValue>> samples;
    for(int s = 0; s < count; ++s)
    {
        std::map<std::string, MetadataValue> knobs;
        for(const auto& knob : descriptor.value("knobs", nlohmann::json::array()))
        {
            const auto name = knob.value("name", std::string());
            if(name == "dtype")
            {
                knobs[name] = dtype;
                continue;
            }
            const auto values = knob.value("values", nlohmann::json::array());
            if(values.empty())
            {
                continue;
            }
            const auto& v
                = values[std::uniform_int_distribution<size_t>(0, values.size() - 1)(rng)];
            if(v.is_string())
            {
                knobs[name] = v.get<std::string>();
            }
            else if(v.is_boolean())
            {
                knobs[name] = v.get<bool>();
            }
            else if(v.is_number_integer())
            {
                knobs[name] = v.get<int64_t>();
            }
        }
        samples.push_back(std::move(knobs));
    }
    return samples;
}

TEST(TestJitkcParamBounds, ThePreCheckNeverChangesAVerdictOnTheConvPorts)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path convRoot = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv");
    const std::vector<std::string> descriptors
        = {"smallc/kernels/conv_smallc_fwd/conv_smallc_fwd",
           "smallc/kernels/conv_smallc_bwd/conv_smallc_bwd",
           "narrow/kernels/conv_narrow_fwd/conv_narrow_fwd",
           "narrow/kernels/conv_narrow_bwd/conv_narrow_bwd",
           "narrow/kernels/conv_narrow_wrw/conv_narrow_wrw",
           "igemm_nchw/kernels/conv_igemm_nchw_bwd/conv_igemm_nchw_bwd",
           "stem_bwd/kernels/conv_stem_bwd/conv_stem_bwd",
           "direct/kernels/conv_direct/conv_direct_fwd",
           "igemm/kernels/conv_igemm/conv_igemm_fwd",
           "wrw/kernels/conv_wrw/conv_wrw",
           "naive/kernels/conv_naive_fwd/conv_naive_fwd"};
    const std::vector<Values> problems = {convValues(8, 64, 64, 1, 56, 3, 1),
                                          convValues(16, 3, 64, 1, 224, 7, 2),
                                          convValues(4, 128, 16, 1, 28, 1, 1),
                                          convValues(2, 4, 256, 1, 32, 3, 2),
                                          convValues(4, 128, 128, 4, 28, 3, 1),
                                          convValues(1, 32, 8, 1, 17, 5, 1)};
    const Device device("gfx942");
    const auto context = device.context();
    int found = 0;
    int compared = 0;
    int preDeclined = 0;
    for(const auto& stem : descriptors)
    {
        const auto path = convRoot / (stem + ".jitkcd.json");
        if(!std::filesystem::is_regular_file(path))
        {
            continue;
        }
        ++found;
        for(const auto& knobs : sampleKnobs(path, "f16", 120))
        {
            KernelDefinition kernel;
            kernel.name = stem;
            kernel.source.kind = KernelSourceKind::JITKC;
            kernel.source.sourceFile = path.filename().string();
            kernel.metadata = knobs;
            kernel.originDirectory = path.parent_path();
            kernel.treeRoot = convRoot;
            for(const auto& values : problems)
            {
                const auto args = makeJitkcArgs();
                for(const auto& [name, value] : values)
                {
                    jitkcArgsSetInt(args.get(), name.c_str(), value);
                }
                const JitkcParamLookup lookup
                    = [&](std::string_view name) -> std::optional<int64_t> {
                    const auto it = values.find(name);
                    return it != values.end() ? std::optional<int64_t>(it->second) : std::nullopt;
                };
                std::string full;
                std::string first;
                try
                {
                    full = checkJitkcMatch(context, kernel, *args);
                }
                catch(const std::exception& e)
                {
                    full = e.what();
                }
                try
                {
                    first = checkJitkcMatch(context, kernel, *args, lookup);
                }
                catch(const std::exception& e)
                {
                    first = e.what();
                }
                ++compared;
                EXPECT_EQ(full.empty(), first.empty()) << stem << ": with the pre-check '" << first
                                                       << "', full check '" << full << "'";
                if(first.rfind("jitkc: the applicability needs", 0) == 0)
                {
                    ++preDeclined;
                }
            }
        }
    }
    if(found == 0)
    {
        GTEST_SKIP() << "the conv ports are not beside this binary";
    }
    // The pre-check is exercised, not just harmless.
    EXPECT_GT(preDeclined, compared / 10) << preDeclined << " of " << compared;
    RecordProperty("compared", compared);
    RecordProperty("pre_declined", preDeclined);
#else
    GTEST_SKIP() << "built without the jitkc conv engines";
#endif
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
