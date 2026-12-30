// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionDgradAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"

/// @file IntegrationGpuGfx950Conv3dFold.cpp
/// The gfx950 conv AOT engines on the 3-D convolutions they run as 2-D ones (ConvAot3dFold.hpp):
/// each fold in each direction and layout, pinned on its engine, against the CPU reference; and
/// the gfx942 engines on the NCDHW video stems.
/// Device suites for wave64 gfx950 and gfx942; each skips on every other GPU.

namespace
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

enum class Direction
{
    FWD,
    DGRAD,
    WGRAD
};

struct Problem3d
{
    std::string name;
    int64_t n;
    int64_t c;
    int64_t k;
    std::array<int64_t, 3> image;
    std::array<int64_t, 3> filter;
    std::array<int64_t, 3> stride;
    std::array<int64_t, 3> pad;

    std::array<int64_t, 3> output() const
    {
        std::array<int64_t, 3> out{};
        for(size_t i = 0; i < out.size(); ++i)
        {
            out[i] = (image[i] + 2 * pad[i] - filter[i]) / stride[i] + 1;
        }
        return out;
    }
};

struct FoldCase
{
    Direction direction;
    Problem3d problem;
    bool ncdhw;
};

void PrintTo(const FoldCase& value, std::ostream* stream)
{
    *stream << value.problem.name << (value.ncdhw ? " NCDHW" : " NDHWC");
}

const std::array<Problem3d, 8>& problems()
{
    static const std::array<Problem3d, 8> s_problems{{
        {"DepthFilter", 2, 64, 64, {8, 14, 14}, {3, 1, 1}, {1, 1, 1}, {1, 0, 0}},
        {"DepthFilterStrided", 2, 64, 64, {8, 14, 14}, {3, 1, 1}, {2, 1, 1}, {1, 0, 0}},
        {"ImageFilter", 2, 64, 64, {4, 28, 28}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}},
        // No channel count the vectorized cells address, and a strided image stem.
        {"ImageStem", 2, 3, 45, {8, 112, 112}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}},
        // K off every chunk and W off every multiple of 8: split over the volumes in place.
        {"ImageFilterOddK", 1, 512, 921, {2, 7, 7}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}},
        {"ImageFilterStrided", 2, 256, 64, {4, 14, 14}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}},
        // Its depth taps are stacked as channels.
        {"VolumeStem", 2, 3, 64, {8, 112, 112}, {3, 7, 7}, {1, 2, 2}, {1, 3, 3}},
        // An odd extent on each axis: the last samples are not the last elements.
        {"StridedPointwise", 2, 64, 128, {7, 28, 27}, {1, 1, 1}, {2, 2, 2}, {0, 0, 0}},
    }};
    return s_problems;
}

std::vector<FoldCase> foldCases()
{
    std::vector<FoldCase> cases;
    for(const auto direction : {Direction::FWD, Direction::DGRAD, Direction::WGRAD})
    {
        for(const auto& problem : problems())
        {
            cases.push_back({direction, problem, true});
            // Strided pointwise and volume stem folds are NCDHW only; the NDHWC stem has no native cell.
            if(problem.name != "StridedPointwise" && problem.name != "ImageStem"
               && problem.name != "VolumeStem")
            {
                cases.push_back({direction, problem, false});
            }
        }
    }
    return cases;
}

std::string caseName(const ::testing::TestParamInfo<FoldCase>& info)
{
    static const std::array<const char*, 3> s_directions{"Fwd", "Dgrad", "Wgrad"};
    return s_directions[static_cast<size_t>(info.param.direction)] + info.param.problem.name
           + (info.param.ncdhw ? "Ncdhw" : "Ndhwc");
}

/// The video stems, which the gfx942 engines run on native NCDHW kernels.
std::vector<FoldCase> stemCases()
{
    std::vector<FoldCase> cases;
    for(const auto& value : foldCases())
    {
        if(value.problem.name == "ImageStem" || value.problem.name == "VolumeStem")
        {
            cases.push_back(value);
        }
    }
    return cases;
}

std::string engineName(Direction direction, const std::string& arch)
{
    static const std::array<const char*, 3> s_engines{"ConvFwdAot", "ConvDgradAot", "ConvWgradAot"};
    return "hipkernel:G" + arch.substr(1) + s_engines[static_cast<size_t>(direction)];
}

class IntegrationGpuConv3dFold : public IntegrationGraphVerificationHarness<float, FoldCase>
{
protected:
    using Base = IntegrationGraphVerificationHarness<float, FoldCase>;
    static constexpr DataType DTYPE = DataType::HALF;

    explicit IntegrationGpuConv3dFold(std::string arch)
        : _arch(std::move(arch))
    {
    }

    void SetUp() override
    {
        Base::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        if(!hipdnn_plugin_sdk::archMatches(
               properties.gcnArchName, _arch, hipdnn_plugin_sdk::ArchMatchMode::PREFIX))
        {
            GTEST_SKIP() << "The packaged convolution family requires " << _arch;
        }
    }

    /// NaN in every element a launch reads without having written it.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        if(bytes > 0)
        {
            ASSERT_EQ(hipMemsetAsync(workspace, 0xFF, bytes, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        }
    }

    static std::shared_ptr<TensorAttributes>
        describe(const std::shared_ptr<TensorAttributes>& tensor,
                 int64_t uid,
                 const std::string& name,
                 int64_t outer,
                 int64_t channels,
                 const std::array<int64_t, 3>& extents,
                 bool ncdhw)
    {
        const auto [d, h, w] = extents;
        const auto image = d * h * w;
        tensor->set_uid(uid)
            .set_name(name)
            .set_dim({outer, channels, d, h, w})
            .set_stride(ncdhw ? std::vector<int64_t>{channels * image, image, h * w, w, 1}
                              : std::vector<int64_t>{channels * image,
                                                     1,
                                                     h * w * channels,
                                                     w * channels,
                                                     channels})
            .set_data_type(DTYPE)
            .set_alignment(16);
        return tensor;
    }

    template <typename Attributes>
    static Attributes attributesOf(const Problem3d& problem)
    {
        const auto list = [](const std::array<int64_t, 3>& values) {
            return std::vector<int64_t>(values.begin(), values.end());
        };
        Attributes attributes;
        attributes.set_name("conv3d_fold")
            .set_padding(list(problem.pad))
            .set_stride(list(problem.stride))
            .set_dilation({1, 1, 1});
        return attributes;
    }

    void matchesTheReference();

private:
    std::string _arch;
};

void IntegrationGpuConv3dFold::matchesTheReference()
{
    const auto direction = GetParam().direction;
    const auto& problem = GetParam().problem;
    const auto ncdhw = GetParam().ncdhw;
    Graph graph;
    graph.set_name("conv3d_fold")
        .set_io_data_type(DTYPE)
        .set_intermediate_data_type(DTYPE)
        .set_compute_data_type(DataType::FLOAT);
    const auto fresh = [] { return std::make_shared<TensorAttributes>(); };
    const auto x = [&](auto tensor, int64_t uid) {
        return describe(tensor, uid, "X", problem.n, problem.c, problem.image, ncdhw);
    };
    const auto w = [&](auto tensor, int64_t uid) {
        return describe(tensor, uid, "W", problem.k, problem.c, problem.filter, ncdhw);
    };
    const auto y = [&](auto tensor, int64_t uid) {
        return describe(tensor, uid, "Y", problem.n, problem.k, problem.output(), ncdhw);
    };
    std::shared_ptr<TensorAttributes> output;
    if(direction == Direction::FWD)
    {
        output = y(graph.conv_fprop(
                       x(fresh(), 1), w(fresh(), 2), attributesOf<ConvFpropAttributes>(problem)),
                   3);
    }
    else if(direction == Direction::DGRAD)
    {
        output = x(graph.conv_dgrad(
                       y(fresh(), 1), w(fresh(), 2), attributesOf<ConvDgradAttributes>(problem)),
                   3);
    }
    else
    {
        output = w(graph.conv_wgrad(
                       y(fresh(), 1), x(fresh(), 2), attributesOf<ConvWgradAttributes>(problem)),
                   3);
    }
    output->set_output(true);

    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(
        graph, hipdnn_data_sdk::utilities::engineNameToId(engineName(direction, _arch)), {}));
    GraphVerificationContext context(graph);
    // FP32 accumulation, then one FP16 store.
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, output, 0.01F, 0.002F));
    verifyBuiltGraph(context, 41);
}

class IntegrationGpuGfx950Conv3dFold : public IntegrationGpuConv3dFold
{
protected:
    IntegrationGpuGfx950Conv3dFold()
        : IntegrationGpuConv3dFold("gfx950")
    {
    }
};

TEST_P(IntegrationGpuGfx950Conv3dFold, MatchesTheReference)
{
    matchesTheReference();
}

class IntegrationGpuGfx942Conv3dFold : public IntegrationGpuConv3dFold
{
protected:
    IntegrationGpuGfx942Conv3dFold()
        : IntegrationGpuConv3dFold("gfx942")
    {
    }
};

TEST_P(IntegrationGpuGfx942Conv3dFold, MatchesTheReference)
{
    matchesTheReference();
}

INSTANTIATE_TEST_SUITE_P(,
                         IntegrationGpuGfx950Conv3dFold,
                         ::testing::ValuesIn(foldCases()),
                         caseName);

INSTANTIATE_TEST_SUITE_P(,
                         IntegrationGpuGfx942Conv3dFold,
                         ::testing::ValuesIn(stemCases()),
                         caseName);

} // namespace
