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
 * @file TestGpuJitkcConvStemBwd.cpp
 * @brief jitkc:conv_stem_bwd on the device, through the engine's own match, prepare (JIT compiles
 *        of conv_stem_bwd_transform and the main kernel from the jitkc source tree) and launch,
 *        against hipDNN's CPU reference, in f32, f16 and bf16: 7x7 stride 2 (channels-first and
 *        channels-last), stride 1 on the space-to-depth view, patchify, a 3-D stem, convolution
 *        mode and output channel counts that are not whole vectors. Per case one config of every
 *        atom and layout form the device's kernel match admits; each relaunch over a scrambled
 *        workspace must reproduce its bits. The jitkc tree test (test_conv_stem_bwd) covers every
 *        admitted config.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using jitkc_conv::ConvDirection;

struct StemCase
{
    std::string name;
    ConvShape shape;
    std::vector<std::string> geoms; // the geometries whose window this case has
};

ConvShape
    shape2d(int64_t c, int64_t k, int64_t h, int64_t w, int64_t f, int64_t pad, int64_t s, bool cl)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = c;
    shape.k = k;
    shape.input = {h, w};
    shape.filter = {f, f};
    shape.prePadding = {pad, pad};
    shape.postPadding = {pad, pad};
    shape.stride = {s, s};
    shape.dilation = {1, 1};
    shape.channelsLast = cl;
    return shape;
}

std::vector<StemCase> stemCases()
{
    std::vector<StemCase> cases;
    cases.push_back({"Stem7x7Nchw", shape2d(3, 16, 30, 34, 7, 3, 2, false), {"s2u4"}});
    cases.push_back({"Stem7x7NhwcOddK", shape2d(3, 45, 26, 30, 7, 3, 2, true), {"s2u4"}});
    auto conv = shape2d(4, 24, 22, 18, 3, 1, 2, true);
    conv.mode = ConvMode::CONVOLUTION;
    cases.push_back({"Stem3x3ConvolutionMode", conv, {"s2u2"}});
    cases.push_back({"Unet3x3Stride1", shape2d(3, 32, 21, 32, 3, 1, 1, false), {"s1u3", "sd2u2"}});
    cases.push_back({"Patchify4x4", shape2d(3, 32, 32, 28, 4, 0, 4, true), {"s4u1"}});
    ConvShape video;
    video.n = 1;
    video.c = 3;
    video.k = 24;
    video.input = {4, 18, 22};
    video.filter = {3, 7, 7};
    video.prePadding = {1, 3, 3};
    video.postPadding = {1, 3, 3};
    video.stride = {1, 2, 2};
    video.dilation = {1, 1, 1};
    video.channelsLast = true;
    cases.push_back({"Video3x7x7", video, {"s2u4t3"}});
    return cases;
}

std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> candidates(const StemCase& c,
                                                                      const std::string& dtype)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> out;
    const std::vector<std::pair<int64_t, int64_t>> mmaTiles{{4, 2}, {2, 4}, {8, 2}};
    const std::vector<std::pair<int64_t, int64_t>> fmaTiles{{16, 2}, {8, 4}};
    for(const auto& geom : c.geoms)
    {
        for(const std::string atom : {"mfma", "mfma_x32", "wmma", "fma"})
        {
            for(const int64_t layout : {int64_t{0}, int64_t{1}})
            {
                for(const int64_t vec : {int64_t{1}, int64_t{4}, int64_t{8}})
                {
                    for(const int64_t nb : {int64_t{3},
                                            int64_t{4},
                                            int64_t{12},
                                            int64_t{16},
                                            int64_t{48},
                                            int64_t{64}})
                    {
                        for(const int64_t kc : {int64_t{8}, int64_t{16}, int64_t{32}})
                        {
                            for(const auto& [th, fm] : atom == "fma" ? fmaTiles : mmaTiles)
                            {
                                out.push_back(stemKernel("conv_stem_bwd",
                                                         {{"dtype", dtype},
                                                          {"atom", atom},
                                                          {"geom", geom},
                                                          {"layout", layout},
                                                          {"vec", vec},
                                                          {"nb", nb},
                                                          {"kc", kc},
                                                          {"th", th},
                                                          {"fm", fm}},
                                                         "conv_stem_bwd_transform"));
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

template <typename T>
void runCase(const StemCase& c)
{
    if(descriptorDirectory("conv_stem_bwd").empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
    std::set<std::string> done; // one config per (geometry, atom, vector form)
    int ran = 0;
    for(const auto& kernel : candidates(c, dtype))
    {
        const auto key = std::get<std::string>(kernel.metadata.at("geom")) + "/"
                         + std::get<std::string>(kernel.metadata.at("atom")) + "/"
                         + std::to_string(std::get<int64_t>(kernel.metadata.at("vec")));
        if(done.count(key) != 0)
        {
            continue;
        }
        if(runConfig<T>(c.shape, ConvDirection::BACKWARD_DATA, packOf("conv_stem_bwd"), kernel))
        {
            done.insert(key);
            ++ran;
        }
    }
    EXPECT_GT(ran, 0) << "no config ran";
}

class TestGpuJitkcConvStemBwd : public ::testing::TestWithParam<StemCase>
{
};

TEST_P(TestGpuJitkcConvStemBwd, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam());
}

TEST_P(TestGpuJitkcConvStemBwd, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam());
}

TEST_P(TestGpuJitkcConvStemBwd, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvStemBwd,
                         ::testing::ValuesIn(stemCases()),
                         [](const auto& info) { return info.param.name; });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
