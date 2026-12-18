// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "engines/jitkc/conv/stem_bwd/JitkcConvStemGpuSupport.hpp"

/**
 * @file TestGpuJitkcConvSmallc.cpp
 * @brief jitkc:conv_smallc_fwd and jitkc:conv_smallc_bwd on the device, through each engine's own
 *        match, prepare (JIT compiles of conv_smallc_format and the main kernel from the jitkc
 *        source tree) and launch, against hipDNN's CPU reference, in f32, f16 and bf16. Per case
 *        one config of every atom and epilogue the device's kernel match admits; each relaunch
 *        over a scrambled workspace must reproduce its bits. The jitkc tree test
 *        (test_conv_smallc) covers every admitted config.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using jitkc_conv::ConvDirection;

struct SmallcCase
{
    std::string name;
    ConvDirection direction;
    ConvShape shape;
    int64_t cmax;
};

std::vector<SmallcCase> smallcCases()
{
    std::vector<SmallcCase> cases;
    ConvShape stem; // 7x7 stride 2, RGB, NCHW
    stem.n = 2;
    stem.c = 3;
    stem.k = 37;
    stem.input = {33, 29};
    stem.filter = {7, 7};
    stem.prePadding = {3, 3};
    stem.postPadding = {3, 3};
    stem.stride = {2, 2};
    stem.dilation = {1, 1};
    cases.push_back({"Stem7x7Nchw", ConvDirection::FORWARD, stem, 3});
    auto stemNhwc = stem;
    stemNhwc.channelsLast = true;
    stemNhwc.k = 32;
    stemNhwc.mode = ConvMode::CONVOLUTION;
    cases.push_back({"Stem7x7NhwcConvolution", ConvDirection::FORWARD, stemNhwc, 3});
    ConvShape grey; // 3x3x3 stride 1, one channel
    grey.n = 1;
    grey.c = 1;
    grey.k = 16;
    grey.input = {5, 11, 13};
    grey.filter = {3, 3, 3};
    grey.prePadding = {1, 1, 1};
    grey.postPadding = {1, 1, 1};
    grey.stride = {1, 1, 1};
    grey.dilation = {1, 1, 1};
    grey.channelsLast = true;
    cases.push_back({"Grey3x3x3", ConvDirection::FORWARD, grey, 1});
    ConvShape head; // backward data of a 3x3 output layer: dx of 40 channels from 3 dy channels
    head.n = 2;
    head.c = 40;
    head.k = 3;
    head.input = {19, 23};
    head.filter = {3, 3};
    head.prePadding = {1, 1};
    head.postPadding = {1, 1};
    head.stride = {1, 1};
    head.dilation = {1, 1};
    cases.push_back({"Head3x3Bwd", ConvDirection::BACKWARD_DATA, head, 4});
    auto headPast = head;
    headPast.channelsLast = true;
    headPast.prePadding = {3, 3};
    headPast.postPadding = {3, 3};
    headPast.mode = ConvMode::CONVOLUTION;
    cases.push_back(
        {"Head3x3BwdPaddingPastFilterConvolution", ConvDirection::BACKWARD_DATA, headPast, 4});
    return cases;
}

/// Candidate configs of a case: every atom, both epilogues, a few tiles. The kernel match picks
/// the ones the device and the graph admit.
std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> candidates(const SmallcCase& c,
                                                                      const std::string& dtype)
{
    const bool fwd = c.direction == ConvDirection::FORWARD;
    const std::string name = fwd ? "conv_smallc_fwd" : "conv_smallc_bwd";
    const auto& f = c.shape.filter;
    const int64_t kd = f.size() == 3 ? f[0] : 1;
    const int64_t r = f[f.size() - 2];
    const int64_t sh = c.shape.stride.back();
    const int64_t sd = c.shape.stride.size() == 3 ? c.shape.stride[0] : 1;
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> out;
    const std::vector<std::array<int64_t, 5>> mma{
        {2, 4, 4, 1, 1}, {4, 2, 2, 2, 2}, {2, 2, 4, 1, 1}};
    const std::vector<std::array<int64_t, 5>> fma{{2, 2, 4, 1, 1}, {4, 4, 4, 2, 2}};
    for(const std::string atom : {"mfma", "mfma_x32", "wmma", "wmma125", "fma"})
    {
        for(const int64_t ep : {int64_t{0}, int64_t{1}})
        {
            for(const auto& t : atom == "fma" ? fma : mma)
            {
                std::vector<std::pair<std::string, Knob>> knobs{{"dtype", dtype},
                                                                {"atom", atom},
                                                                {"kd", kd},
                                                                {"r", r},
                                                                {"cmax", c.cmax},
                                                                {"fm", t[0]},
                                                                {"fn", t[1]},
                                                                {"wm", t[2]},
                                                                {"wq", t[3]},
                                                                {"wn", t[4]},
                                                                {"ep", ep}};
                if(fwd)
                {
                    knobs.emplace_back("sd", sd);
                    knobs.emplace_back("sh", sh);
                }
                out.push_back(stemKernel(name, knobs, "conv_smallc_format"));
            }
        }
    }
    return out;
}

template <typename T>
void runCase(const SmallcCase& c)
{
    const std::string name
        = c.direction == ConvDirection::FORWARD ? "conv_smallc_fwd" : "conv_smallc_bwd";
    if(descriptorDirectory(name).empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
    std::set<std::pair<std::string, int64_t>> done; // one config per (atom, epilogue)
    int ran = 0;
    for(const auto& kernel : candidates(c, dtype))
    {
        const auto atom = std::get<std::string>(kernel.metadata.at("atom"));
        const auto ep = std::get<int64_t>(kernel.metadata.at("ep"));
        if(done.count({atom, ep}) != 0)
        {
            continue;
        }
        if(runConfig<T>(c.shape, c.direction, packOf(name), kernel))
        {
            done.insert({atom, ep});
            ++ran;
        }
    }
    EXPECT_GT(ran, 0) << "no config ran";
}

class TestGpuJitkcConvSmallc : public ::testing::TestWithParam<SmallcCase>
{
};

TEST_P(TestGpuJitkcConvSmallc, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam());
}

TEST_P(TestGpuJitkcConvSmallc, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam());
}

TEST_P(TestGpuJitkcConvSmallc, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvSmallc,
                         ::testing::ValuesIn(smallcCases()),
                         [](const auto& info) { return info.param.name; });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
