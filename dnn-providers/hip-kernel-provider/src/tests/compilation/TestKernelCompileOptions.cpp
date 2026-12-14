// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "compilation/KernelCompileOptions.hpp"
#include <algorithm>
#include <cstddef>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hip_kernel_provider::compilation;
using namespace hip_kernel_provider::core::utils;

namespace hip_kernel_provider::tests
{

enum class TensorLayout
{
    NCHW,
    NHWC
};

class TestKernelCompileOptions : public ::testing::Test
{
protected:
    hipDeviceProp_t _deviceProps = {};
    const TensorAttributes* _inputTensorAttrs = nullptr;
    flatbuffers::FlatBufferBuilder _fbb;
    std::unique_ptr<GraphWrapper> _graph;

    void setUpTestCase(DataType dataType = DataType::FLOAT,
                       TensorLayout layout = TensorLayout::NCHW,
                       const char* archName = "gfx942")
    {
        // Setup Device Properties
        _deviceProps.multiProcessorCount = 60;
        _deviceProps.warpSize = 64;
        std::snprintf(_deviceProps.gcnArchName, sizeof(_deviceProps.gcnArchName), "%s", archName);

        const std::vector<int64_t> dims = {1, 3, 224, 224};
        std::vector<int64_t> strides;

        // Setup input tensor attributes based on data type and layout
        if(layout == TensorLayout::NCHW)
        {
            strides = hipdnn_data_sdk::utilities::generateStrides(
                dims, hipdnn_data_sdk::utilities::TensorLayout::NCHW.strideOrder);
        }
        else if(layout == TensorLayout::NHWC)
        {
            strides = hipdnn_data_sdk::utilities::generateStrides(
                dims, hipdnn_data_sdk::utilities::TensorLayout::NHWC.strideOrder);
        }
        else
        {
            throw std::invalid_argument("Unsupported tensor layout");
        }

        const std::vector<flatbuffers::Offset<TensorAttributes>> tensorAttrs
            = {CreateTensorAttributesDirect(_fbb, 1, "tensor", dataType, &strides, &dims)};
        const std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

        const auto graphOffset
            = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(_fbb,
                                                                      "test",
                                                                      DataType::FLOAT,
                                                                      DataType::HALF,
                                                                      DataType::BFLOAT16,
                                                                      &tensorAttrs,
                                                                      &nodes);

        _fbb.Finish(graphOffset);
        _graph = std::make_unique<GraphWrapper>(_fbb.GetBufferPointer(), _fbb.GetSize());

        _inputTensorAttrs = _graph->getTensorMap().at(1);
    }

    auto static hasOption(const std::vector<std::string>& opts, const std::string& val)
    {
        return std::find(opts.begin(), opts.end(), val) != opts.end();
    }
};

class TestKernelCompileOptionsNchwFp32 : public TestKernelCompileOptions
{
};

TEST_F(TestKernelCompileOptionsNchwFp32, VerifiesOptions)
{
    setUpTestCase(DataType::FLOAT, TensorLayout::NCHW);

    const KernelCompileOptions options(_inputTensorAttrs, _deviceProps);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYOUT_CHANNEL_LAST=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP32=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP16=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFP16=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_RNE_BFLOAT16=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_AMDGCN=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX103X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX110X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX115X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX120X=0"));
    EXPECT_TRUE(hasOption(options, "--offload-arch=gfx942"));
}

class TestKernelCompileOptionsNhwcBfp16 : public TestKernelCompileOptions
{
};

TEST_F(TestKernelCompileOptionsNhwcBfp16, VerifiesOptions)
{
    setUpTestCase(DataType::BFLOAT16, TensorLayout::NHWC);

    const KernelCompileOptions options(_inputTensorAttrs, _deviceProps);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYOUT_CHANNEL_LAST=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP32=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP16=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFP16=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_RNE_BFLOAT16=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_AMDGCN=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX103X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX110X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX115X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX120X=0"));
    EXPECT_TRUE(hasOption(options, "--offload-arch=gfx942"));
}

TEST_F(TestKernelCompileOptions, VerifyAddCustomOptions)
{
    setUpTestCase();

    KernelCompileOptions options(_inputTensorAttrs, _deviceProps);

    options.add("HIP_PLUGIN_TEST_INT", 42);
    options.add("HIP_PLUGIN_TEST_STRING", std::string("hello"));
    options.add("HIP_PLUGIN_TEST_BOOL", true);

    // Verify expected options
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYOUT_CHANNEL_LAST=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP32=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP16=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFP16=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_RNE_BFLOAT16=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_AMDGCN=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX103X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX110X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX115X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX120X=0"));
    EXPECT_TRUE(hasOption(options, "--offload-arch=gfx942"));

    // Verify custom options
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_TEST_INT=42"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_TEST_STRING=hello"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_TEST_BOOL=1"));
}

TEST_F(TestKernelCompileOptions, VerifiesArchOptions)
{
    setUpTestCase(DataType::HALF, TensorLayout::NHWC, "gfx110");

    const KernelCompileOptions options(_inputTensorAttrs, _deviceProps);

    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_LAYOUT_CHANNEL_LAST=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP32=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FP16=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFP16=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_RNE_BFLOAT16=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_FPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_BFPMIX=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_AMDGCN=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX103X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX110X=1"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX115X=0"));
    EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX120X=0"));
    EXPECT_TRUE(hasOption(options, "--offload-arch=gfx110"));
}

// The DPP inline asm is gated by a per-arch denylist that does not cover gfx117x/gfx125x, so
// HIP_PLUGIN_USE_AMDGCN must stay 0 for every architecture until the gating moves to __GFX9__.
TEST_F(TestKernelCompileOptions, KeepsAmdgcnDisabledForAllArchitectures)
{
    for(const char* arch :
        {"gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1170", "gfx1201", "gfx1250"})
    {
        setUpTestCase(DataType::FLOAT, TensorLayout::NCHW, arch);

        const KernelCompileOptions options(_inputTensorAttrs, _deviceProps);

        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_USE_AMDGCN=0")) << arch;
    }
}

TEST_F(TestKernelCompileOptions, UnlistedArchitecturesHaveNoArchFlags)
{
    for(const char* arch : {"gfx1170", "gfx1250"})
    {
        setUpTestCase(DataType::FLOAT, TensorLayout::NCHW, arch);

        const KernelCompileOptions options(_inputTensorAttrs, _deviceProps);

        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX103X=0")) << arch;
        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX110X=0")) << arch;
        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX115X=0")) << arch;
        EXPECT_TRUE(hasOption(options, "-DHIP_PLUGIN_GFX120X=0")) << arch;
    }
}

namespace
{

const std::vector<std::string> BASE_OPTIONS_GFX942
    = {"-std=c++17", "-nostdinc", "-nostdinc++", "--offload-arch=gfx942"};

/// The name of each `-DNAME=VALUE` option after the base options, in emitted order.
std::vector<std::string> defineNames(const std::vector<std::string>& options)
{
    std::vector<std::string> names;
    for(size_t i = BASE_OPTIONS_GFX942.size(); i < options.size(); ++i)
    {
        const auto& option = options[i];
        EXPECT_EQ(option.rfind("-D", 0), 0u) << option << " follows the base options";
        names.push_back(option.substr(2, option.find('=') - 2));
    }
    return names;
}

std::vector<std::string> baseOptionsOf(const std::vector<std::string>& options)
{
    const auto count = std::min(options.size(), BASE_OPTIONS_GFX942.size());
    return {options.begin(), options.begin() + static_cast<std::ptrdiff_t>(count)};
}

} // namespace

TEST_F(TestKernelCompileOptions, EmitsHermeticBaseOptionsFirstInFixedOrder)
{
    setUpTestCase();

    const std::vector<std::string> fromTensor
        = KernelCompileOptions(_inputTensorAttrs, _deviceProps);
    const std::vector<std::string> fromArch = KernelCompileOptions(std::string("gfx942"));

    EXPECT_EQ(baseOptionsOf(fromTensor), BASE_OPTIONS_GFX942);
    EXPECT_EQ(baseOptionsOf(fromArch), BASE_OPTIONS_GFX942);
}

TEST_F(TestKernelCompileOptions, EmitsDefinesSortedByName)
{
    setUpTestCase();

    KernelCompileOptions options(_inputTensorAttrs, _deviceProps);
    options.add("ZZ_LAST", 1);
    options.add("HIP_PLUGIN_A0", 1);
    options.add("AA_FIRST", std::string("x"));
    options.add("HIP_PLUGIN_A", true);

    const std::vector<std::string> emitted = options;
    const auto names = defineNames(emitted);

    ASSERT_FALSE(names.empty());
    EXPECT_TRUE(std::is_sorted(names.begin(), names.end()));
    EXPECT_EQ(names.front(), "AA_FIRST");
    EXPECT_EQ(names.back(), "ZZ_LAST");

    // Sorted by name, not by the whole option: "-DHIP_PLUGIN_A0=1" sorts before
    // "-DHIP_PLUGIN_A=1" as a string, since '0' < '='.
    const auto a = std::find(names.begin(), names.end(), "HIP_PLUGIN_A");
    const auto a0 = std::find(names.begin(), names.end(), "HIP_PLUGIN_A0");
    ASSERT_NE(a, names.end());
    ASSERT_NE(a0, names.end());
    EXPECT_TRUE(a < a0);
}

TEST(TestKernelCompileOptionsOrdering, SameDefinesInAnyInsertionOrderGiveIdenticalOptions)
{
    KernelCompileOptions forward(std::string("gfx942"));
    forward.add("HIP_PLUGIN_ALPHA", 1);
    forward.add("HIP_PLUGIN_BETA", std::string("float"));
    forward.add("HIP_PLUGIN_GAMMA", true);
    forward.add("HIP_PLUGIN_DELTA", 64);

    KernelCompileOptions reversed(std::string("gfx942"));
    reversed.add("HIP_PLUGIN_DELTA", 32);
    reversed.add("HIP_PLUGIN_EPSILON", 7);
    reversed.add("HIP_PLUGIN_GAMMA", false);
    reversed.add("HIP_PLUGIN_BETA", std::string("float"));
    reversed.add("HIP_PLUGIN_ALPHA", 1);
    reversed.update("HIP_PLUGIN_DELTA", 64);
    reversed.update("HIP_PLUGIN_GAMMA", true);
    reversed.remove("HIP_PLUGIN_EPSILON");

    const std::vector<std::string> forwardOptions = forward;
    const std::vector<std::string> reversedOptions = reversed;
    EXPECT_EQ(forwardOptions, reversedOptions);
}

TEST(TestKernelCompileOptionsOrdering, ReAddingADefineReplacesItsValue)
{
    KernelCompileOptions options(std::string("gfx942"));
    options.add("HIP_PLUGIN_REPEATED", 1);
    options.add("HIP_PLUGIN_REPEATED", 2);

    const std::vector<std::string> emitted = options;
    const auto names = defineNames(emitted);

    EXPECT_EQ(std::count(names.begin(), names.end(), "HIP_PLUGIN_REPEATED"), 1);
    EXPECT_NE(std::find(emitted.begin(), emitted.end(), "-DHIP_PLUGIN_REPEATED=2"), emitted.end());
}

};
