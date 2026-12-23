// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "unit_conv_solver.hpp"

#include "get_handle.hpp"

#include <optional>
#include <string>

MIOPEN_LIB_ENV_VAR(MIOPEN_ENABLE_HIPCONV_FAST)

#if defined(MIOPEN_USE_HIPCONV) && MIOPEN_USE_HIPCONV

#if MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK
#include <miopen/conv/heuristics/lgbm_common.hpp>
#include <miopen/conv/heuristics/lgbm_pcfg_metadata.hpp>
#include <miopen/conv/heuristics/lgbm_pcfg_pick.hpp>

#include <algorithm>
#include <string>
#endif

using Config   = miopen::solver::conv::PerformanceConfigConvHipConv;
using TestCase = miopen::unit_tests::ConvTestCase;

using CPU_PerfConfig_ConvHipConv_NONE = ::testing::TestWithParam<int>;

// A kernel label contains commas, which field-wise perf-config serialization would split on.
TEST_P(CPU_PerfConfig_ConvHipConv_NONE, SerializeRoundTrip)
{
    Config stored;
    stored.descriptor = "direct[tile_size_k=256,tile_size_n=1,tile_size_h=16,tile_size_w=16]";

    Config loaded;
    ASSERT_TRUE(loaded.Deserialize(stored.ToString()));
    EXPECT_EQ(loaded.descriptor, stored.descriptor);
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_PerfConfig_ConvHipConv_NONE, ::testing::Values(0));

using GPU_PerfConfig_ConvHipConv_FP16 = ::testing::TestWithParam<int>;

// A perf-db record selects its config only under the hipconv minor version that wrote it.
TEST_P(GPU_PerfConfig_ConvHipConv_FP16, VersionStamp)
{
    if(!IsHipConvSupportedByDevice())
        GTEST_SKIP();

    constexpr auto type   = miopenHalf;
    constexpr auto layout = miopenTensorNHWC;
    // clang-format off
    const auto test_case = TestCase{{type, layout, {7, 64, 8, 8}}, {type, layout, {128, 64, 3, 3}}, type, {{1, 1}, {1, 1}, {1, 1}}};
    // clang-format on
    const auto problem = test_case.GetProblemDescription(miopen::conv::Direction::Forward);

    auto&& handle = get_handle();
    auto ctx      = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);

    const auto solver = miopen::solver::conv::ConvHipConv{};
    ASSERT_TRUE(solver.IsApplicable(ctx, problem));

    // The kernel a stored record selects, or nullptr if it is rejected.
    const auto load = [&](const std::string& stored) -> void* {
        Config config;
        config.Deserialize(stored);
        return solver.IsValidPerformanceConfig(ctx, problem, config) ? config.kernel : nullptr;
    };

    // IsValidPerformanceConfig sets config.descriptor from config.index.
    int configs = 0;
    for(;; ++configs)
    {
        Config config;
        config.index = configs;
        if(!solver.IsValidPerformanceConfig(ctx, problem, config))
            break;
        const auto record = config.ToString();
        const auto colon  = record.find(':');
        ASSERT_NE(colon, std::string::npos) << record;
        const auto version = record.substr(0, colon);
        EXPECT_NE(version, "unknown");
        const auto body = record.substr(colon + 1);

        ASSERT_NE(config.kernel, nullptr) << record;
        EXPECT_EQ(load(record), config.kernel) << record;
        EXPECT_EQ(load("v999.999:" + body), nullptr) << record;
        EXPECT_EQ(load(version + "0:" + body), nullptr) << record;
        EXPECT_EQ(load("unknown:" + body), nullptr) << record;
        EXPECT_EQ(load(body), nullptr) << record;
    }
    // Config 0 alone would not catch a record resolving to the default config.
    EXPECT_GE(configs, 2);
}

#if MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK
static bool HeldOutOfPickerOnDevice(const miopen::Handle& handle)
{
    using miopen::conv::Direction;
    const auto gfx_id = miopen::ai::lgbm::NormalizeArchName(handle.GetDeviceName());
    for(const auto dir : {Direction::Forward, Direction::BackwardData, Direction::BackwardWeights})
    {
        if(!miopen::ai::lgbm::pcfg::HeldOutOfPicker("ConvHipConv", gfx_id, dir))
            return false;
    }
    return true;
}

// The perf-config picker's ConvHipConv candidates for this device carry this build's config
// version. IsValidPerformanceConfig rejects a record of any other version, so a model left on
// an older version after a hipconv config bump would run the default config on every problem.
TEST_P(GPU_PerfConfig_ConvHipConv_FP16, PickerCatalogVersion)
{
    if(!IsHipConvSupportedByDevice())
        GTEST_SKIP();
    if(HeldOutOfPickerOnDevice(get_handle()))
        GTEST_SKIP() << "ConvHipConv is held out of the perf-config picker";

    const auto& meta  = miopen::ai::lgbm::pcfg::LgbmPcfgMetadata::Get();
    const auto* model = meta.IsReady() ? meta.Find("ConvHipConv") : nullptr;
    if(model == nullptr)
        GTEST_SKIP() << "no ConvHipConv perf-config model installed";

    constexpr auto type   = miopenHalf;
    constexpr auto layout = miopenTensorNHWC;
    // clang-format off
    const auto test_case = TestCase{{type, layout, {7, 64, 8, 8}}, {type, layout, {128, 64, 3, 3}}, type, {{1, 1}, {1, 1}, {1, 1}}};
    // clang-format on
    const auto problem = test_case.GetProblemDescription(miopen::conv::Direction::Forward);

    auto&& handle = get_handle();
    auto ctx      = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);

    const auto record =
        miopen::solver::conv::ConvHipConv{}.GetDefaultPerformanceConfig(ctx, problem).ToString();
    const auto colon = record.find(':');
    ASSERT_NE(colon, std::string::npos) << record;
    const auto version = record.substr(0, colon + 1);

    const auto gfx_id = handle.GetDeviceName();
    int candidates    = 0;
    for(const auto& [key, bucket] : model->buckets)
    {
        if(key.substr(0, key.find('|')) != gfx_id)
            continue;
        for(const auto& candidate : bucket)
        {
            // An empty desc stands for the solver's default config.
            if(candidate.desc.empty())
                continue;
            EXPECT_TRUE(candidate.desc.starts_with(version)) << key << ": " << candidate.desc;
            ++candidates;
        }
    }
    if(candidates == 0)
        GTEST_SKIP() << "no ConvHipConv picker candidates for " << gfx_id;
}

// gfx950 backward weights uses a pick only when its score beats the default config's score by a
// margin. Forward never asks for the default config, the default config's record is one of the
// candidates PickConfig scores, PickConfig abstains when the default is not among them, and a pick
// that clears the margin is never the default itself.
TEST_P(GPU_PerfConfig_ConvHipConv_FP16, PickerDefaultMargin)
{
    if(!IsTestSupportedByDevice(Gpu::gfx950))
        GTEST_SKIP();
    if(HeldOutOfPickerOnDevice(get_handle()))
        GTEST_SKIP() << "ConvHipConv is held out of the perf-config picker";

    const auto& meta  = miopen::ai::lgbm::pcfg::LgbmPcfgMetadata::Get();
    const auto* model = meta.IsReady() ? meta.Find("ConvHipConv") : nullptr;
    if(model == nullptr)
        GTEST_SKIP() << "no ConvHipConv perf-config model installed";

    using miopen::ai::lgbm::pcfg::PickConfig;
    using miopen::conv::Direction;

    constexpr auto type   = miopenHalf;
    constexpr auto layout = miopenTensorNHWC;
    // clang-format off
    const auto test_case = TestCase{{type, layout, {7, 64, 8, 8}}, {type, layout, {128, 64, 3, 3}}, type, {{1, 1}, {1, 1}, {1, 1}}};
    // clang-format on

    auto&& handle     = get_handle();
    auto ctx          = miopen::ExecutionContext{&handle};
    const auto solver = miopen::solver::conv::ConvHipConv{};

    int asked = 0;

    const auto fwd = test_case.GetProblemDescription(Direction::Forward);
    fwd.SetupFloats(ctx);
    const auto fwd_picks = PickConfig("ConvHipConv", fwd, handle, [&] {
        ++asked;
        return std::string{};
    });
    EXPECT_FALSE(fwd_picks.empty());
    EXPECT_EQ(asked, 0);

    const auto wrw = test_case.GetProblemDescription(Direction::BackwardWeights);
    wrw.SetupFloats(ctx);
    ASSERT_TRUE(solver.IsApplicable(ctx, wrw));

    const auto key =
        handle.GetDeviceName() + "|" +
        std::to_string(miopen::ai::lgbm::DirectionPerfDbCode(Direction::BackwardWeights)) + "|" +
        miopen::ai::lgbm::DataTypeName(type);
    const auto bucket = model->buckets.find(key);
    ASSERT_NE(bucket, model->buckets.end()) << key;

    const auto record = solver.GetDefaultPerformanceConfig(ctx, wrw).ToString();
    EXPECT_TRUE(std::any_of(bucket->second.begin(),
                            bucket->second.end(),
                            [&](const auto& candidate) { return candidate.desc == record; }))
        << record;

    EXPECT_TRUE(
        PickConfig("ConvHipConv", wrw, handle, [] { return std::string{"not-a-config"}; }).empty());

    asked             = 0;
    const auto picked = PickConfig("ConvHipConv", wrw, handle, [&] {
        ++asked;
        return record;
    });
    EXPECT_EQ(asked, 1);
    EXPECT_EQ(std::find(picked.begin(), picked.end(), record), picked.end());
}
#endif // MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK

// Cook-Toom configs require MIOPEN_ENABLE_HIPCONV_FAST.
//
// Without the variable, ConvHipConv offers none and rejects a perf-db record that names one. With
// it set, cook_toom_f43 is the default config on this layer.
TEST_P(GPU_PerfConfig_ConvHipConv_FP16, FastConvNeedsTheVariable)
{
    if(!IsHipConvSupportedByDevice(Gpu::gfx125X))
        GTEST_SKIP();

    constexpr auto type   = miopenHalf;
    constexpr auto layout = miopenTensorNHWC;
    // clang-format off
    const auto test_case = TestCase{{type, layout, {1, 512, 8, 32}}, {type, layout, {192, 512, 7, 7}}, type, {{3, 3}, {1, 1}, {1, 1}}};
    // clang-format on
    const auto problem = test_case.GetProblemDescription(miopen::conv::Direction::Forward);

    auto&& handle = get_handle();
    auto ctx      = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);
    const auto solver = miopen::solver::conv::ConvHipConv{};

    const auto is_fast = [](const std::string& record) {
        return record.find(":cook_toom_f43") != std::string::npos;
    };

    std::string fast_record;
    {
        const ScopedEnvironment<bool> fast(MIOPEN_ENABLE_HIPCONV_FAST, true);
        fast_record = solver.GetDefaultPerformanceConfig(ctx, problem).ToString();
        ASSERT_TRUE(is_fast(fast_record)) << fast_record;
    }

    const ScopedEnvironment<bool> unset(MIOPEN_ENABLE_HIPCONV_FAST);
    // Without the variable ConvHipConv need not apply: Cook-Toom can be the only kernel.
    for(int index = 0; solver.IsApplicable(ctx, problem); ++index)
    {
        Config config;
        config.index = index;
        if(!solver.IsValidPerformanceConfig(ctx, problem, config))
            break;
        EXPECT_FALSE(is_fast(config.ToString())) << config.ToString();
    }

    Config stored;
    ASSERT_TRUE(stored.Deserialize(fast_record));
    EXPECT_FALSE(solver.IsValidPerformanceConfig(ctx, problem, stored)) << fast_record;
}

INSTANTIATE_TEST_SUITE_P(Standard, GPU_PerfConfig_ConvHipConv_FP16, ::testing::Values(0));

#endif // MIOPEN_USE_HIPCONV
