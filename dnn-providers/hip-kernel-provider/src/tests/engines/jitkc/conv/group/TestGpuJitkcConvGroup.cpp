// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvSiblingTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/group/JitkcConvGroupTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvGroup.cpp
 * @brief jitkc:conv_group_{fwd,bwd,wrw} and the _tf32 siblings on the device, through each engine's
 *        own match, plan, prepare (JIT compiles of the main kernel and its auxiliaries in the
 *        jitkc source tree) and launch, against hipDNN's CPU reference (fprop, dgrad), in f32,
 *        f16 and bf16: every form (halo, in-place channels-first, row streaming, wide, FMA, the
 *        phase-fused backward data, three-bf16) the device builds and the case admits. Each run
 *        is relaunched and must reproduce its bits. The kernel-tree test
 *        (src/tests/engines/jitkc/conv/group/kernels/test_conv_group.cpp) runs every catalog config; this one runs the
 *        engine's plan (staging, phases, workspace) around a representative config of each form.
 *        The three-bf16 siblings also run alone (TestGpuJitkcConvGroupTf32) on a wide-group f32
 *        graph with their shipped catalogs, and must run on the CDNA targets they ship to.
 *
 * The CPU reference computes cross-correlation only, so a convolution-mode case is checked
 * against it with the filter reflected on the host.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_group_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

void forEachIndex(const std::vector<int64_t>& dims,
                  const std::function<void(const std::vector<int64_t>&)>& visit)
{
    std::vector<int64_t> index(dims.size(), 0);
    while(true)
    {
        visit(index);
        size_t axis = dims.size();
        while(axis > 0)
        {
            --axis;
            if(++index[axis] < dims[axis])
            {
                break;
            }
            index[axis] = 0;
            if(axis == 0)
            {
                return;
            }
        }
    }
}

int64_t offsetOf(const std::vector<int64_t>& index, const std::vector<int64_t>& strides)
{
    int64_t offset = 0;
    for(size_t axis = 0; axis < index.size(); ++axis)
    {
        offset += index[axis] * strides[axis];
    }
    return offset;
}

template <typename T>
void reflectFilter(Tensor<T>& filter, Tensor<T>& reflected)
{
    const auto& dims = filter.dims();
    const auto* source = static_cast<const T*>(filter.rawHostData());
    auto* target = static_cast<T*>(reflected.rawHostData());
    forEachIndex(dims, [&](const std::vector<int64_t>& index) {
        auto mirror = index;
        for(size_t axis = 2; axis < dims.size(); ++axis)
        {
            mirror[axis] = dims[axis] - 1 - index[axis];
        }
        target[offsetOf(mirror, reflected.strides())] = source[offsetOf(index, filter.strides())];
    });
    reflected.markHostModified();
}

template <typename T>
float storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1.2e-7f;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 9.8e-4f;
    }
    else
    {
        return 7.9e-3f;
    }
}

template <typename T>
DataType dataTypeOf()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return DataType::FLOAT;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return DataType::HALF;
    }
    else
    {
        return DataType::BFLOAT16;
    }
}

struct DeviceCase
{
    std::string name;
    ConvShape shape;
};

ConvShape grouped(
    int64_t c, int64_t groups, std::vector<int64_t> input, bool channelsLast, int64_t stride = 1)
{
    ConvShape shape;
    shape.c = c;
    shape.k = c;
    shape.groups = groups;
    shape.input = std::move(input);
    shape.filter.assign(shape.input.size(), 3);
    shape.prePadding.assign(shape.input.size(), 1);
    shape.postPadding.assign(shape.input.size(), 1);
    shape.stride.assign(shape.input.size(), stride);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"NhwcGroups4", grouped(64, 16, {9, 21}, true)});
    cases.push_back({"NchwGroups8", grouped(64, 8, {7, 21}, false)});
    cases.push_back({"NhwcGroups2", grouped(32, 16, {5, 17}, true)});
    cases.push_back({"NchwGroups16Stride2", grouped(64, 4, {13, 18}, false, 2)});
    cases.push_back({"NhwcGroups4Stride2", grouped(64, 16, {13, 34}, true, 2)});
    cases.push_back({"NhwcGroups32", grouped(64, 2, {9, 21}, true)});
    cases.push_back({"NchwGroups24", grouped(48, 2, {7, 15}, false)});
    cases.push_back({"NchwGroups48Stride2", grouped(96, 2, {11, 17}, false, 2)});
    auto asym = grouped(32, 8, {10, 18}, true);
    asym.prePadding = {2, 0};
    asym.postPadding = {0, 1};
    cases.push_back({"NhwcGroups4AsymmetricPadding", asym});
    auto conv = grouped(64, 8, {9, 17}, true);
    conv.mode = ConvMode::CONVOLUTION;
    cases.push_back({"NhwcGroups8ConvolutionMode", conv});
    cases.push_back({"NdhwcGroups4", grouped(32, 8, {4, 7, 19}, true)});
    const auto deepStrided = grouped(32, 4, {5, 9, 18}, false, 2);
    cases.push_back({"NcdhwGroups8Stride2", deepStrided});
    auto depth = grouped(32, 16, {6, 7, 9}, true);
    depth.stride = {2, 1, 1};
    cases.push_back({"NdhwcGroups2DepthStride2", depth});
    return cases;
}

/// One representative config of every form; a config the device or the case does not take is
/// skipped (the kernel matcher declines it).
struct Named
{
    std::string name;
    GroupConfig config;
    bool tf32 = false;
    /// Backward weights: the config's knobs but the dtype and stride.
    Knobs wrw;
};

Knobs wrwConfig(const std::string& form,
                int64_t th,
                int64_t tw,
                int64_t cb,
                int64_t cf,
                int64_t nbo,
                int64_t cg,
                int64_t px)
{
    return {{"form", form},
            {"th", th},
            {"tw", tw},
            {"cb", cb},
            {"cf", cf},
            {"nbi", int64_t{form == "wide" ? 2 : 0}},
            {"nbo", nbo},
            {"cg", cg},
            {"px", px}};
}

std::vector<Named> configs(ConvDirection direction)
{
    std::vector<Named> out;
    if(direction == ConvDirection::BACKWARD_WEIGHTS)
    {
        for(const int64_t cf : {0, 1})
        {
            const std::string tag = cf == 1 ? "_cf" : "";
            out.push_back({"mma1" + tag, {}, false, wrwConfig("mma", 8, 16, 1, cf, 0, 0, 0)});
            out.push_back({"mma4" + tag, {}, false, wrwConfig("mma", 4, 14, 4, cf, 0, 0, 0)});
            out.push_back({"wide" + tag, {}, false, wrwConfig("wide", 4, 16, 0, cf, 2, 0, 0)});
            out.push_back({"wide_tf32" + tag, {}, true, wrwConfig("wide", 4, 16, 0, cf, 2, 0, 0)});
            for(const int64_t cg : {2, 4, 8, 16})
            {
                out.push_back({"fma" + std::to_string(cg) + tag,
                               {},
                               false,
                               wrwConfig("fma", 4, 16, 1, cf, 0, cg, 4)});
            }
        }
        return out;
    }
    const GroupConfig halo;
    out.push_back({"halo", halo, false, {}});
    GroupConfig cf = halo;
    cf.cf = 1;
    out.push_back({"halo_cf", cf, false, {}});
    GroupConfig rows;
    rows.form = "rows";
    rows.th = 32;
    rows.wp = 2;
    rows.cb = 4;
    rows.rs = 1;
    out.push_back({"rows", rows, false, {}});
    GroupConfig pf;
    pf.th = 2;
    pf.wp = 1;
    pf.cb = 2;
    pf.pf = 1;
    out.push_back({"halo_pf", pf, false, {}});
    for(const int64_t nbi : {2, 3})
    {
        GroupConfig wide;
        wide.form = "wide";
        wide.th = 4;
        wide.wp = 1;
        wide.cb = 0;
        wide.nbi = nbi;
        wide.nbo = nbi;
        out.push_back({"wide" + std::to_string(nbi), wide, false, {}});
        wide.cf = 1;
        out.push_back({"wide_cf" + std::to_string(nbi), wide, false, {}});
        wide.cf = 0;
        out.push_back({"wide_tf32_" + std::to_string(nbi), wide, true, {}});
        GroupConfig widePf = wide;
        widePf.pf = 1;
        widePf.nbo = 1;
        out.push_back({"wide_pf" + std::to_string(nbi), widePf, false, {}});
    }
    for(const int64_t cg : {2, 4, 8, 16})
    {
        GroupConfig fma;
        fma.form = "fma";
        fma.th = 4;
        fma.wp = 0;
        fma.cb = 1;
        fma.cg = cg;
        fma.oc = 4;
        fma.px = 2;
        out.push_back({"fma" + std::to_string(cg), fma, false, {}});
    }
    return out;
}

/// Runs @p named on the case through its engine; adds one to @p ran when it ran.
template <typename T>
void runConfig(ConvShape shape, ConvDirection direction, const Named& named, int& ran)
{
    shape.dataType = dataTypeOf<T>();
    const bool forward = direction == ConvDirection::FORWARD;
    const bool weights = direction == ConvDirection::BACKWARD_WEIGHTS;
    std::string dir = "bwd";
    if(forward)
    {
        dir = "fwd";
    }
    else if(weights)
    {
        dir = "wrw";
    }
    const std::string engine = "conv_group_" + dir + (named.tf32 ? "_tf32" : "");
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = groupPack(engine);
    const auto bound = matchesGraph(pack, fixture.context());
    if(!bound.has_value())
    {
        return;
    }
    const int64_t t = shape.filter.size() == 3 ? shape.filter[0] : 1;
    const int64_t depthStride = shape.stride.size() == 3 ? shape.stride[0] : 1;
    Knobs knobs;
    if(weights)
    {
        knobs = {{"dtype", std::string(jitkc_conv::jitkcDataTypeName(shape.dataType))},
                 {"stride", shape.stride.back()}};
        knobs.insert(knobs.end(), named.wrw.begin(), named.wrw.end());
        if(named.tf32)
        {
            knobs.emplace_back("math", int64_t{1});
        }
    }
    else
    {
        knobs = groupKnobs(dir,
                           std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)),
                           named.config,
                           t,
                           shape.stride.back(),
                           t == 3 ? depthStride : 1,
                           named.tf32);
    }
    const auto kernel = groupKernel(engine, knobs);
    if(!matchesKernel(pack, fixture.context(), kernel, *bound))
    {
        return;
    }
    SCOPED_TRACE(named.name);
    const auto& handler = dispatchHandler(pack);
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
           && std::getenv("JITKC_WORKER_PATH") == nullptr)
        {
            GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
        }
        FAIL() << "prepare: " << e.what();
    }
    ASSERT_NE(prepared, nullptr);
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    void* workspace = nullptr;
    if(workspaceBytes > 0)
    {
        ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
    }

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 1234;
    Tensor<T>* writtenPtr = &x;
    if(forward)
    {
        writtenPtr = &y;
    }
    else if(weights)
    {
        writtenPtr = &w;
    }
    Tensor<T>& written = *writtenPtr;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 2);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    written.fillWithSentinelValue();

    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);
    };
    launch();
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), written, nullptr, 0));
    written.markDeviceModified();

    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reference(written.dims(), written.strides());
    Tensor<T> reflectedW(spec.w.dims, spec.w.strides);
    if(reflect && !weights)
    {
        reflectFilter(w, reflectedW);
    }
    const Tensor<T>& filter = reflect ? reflectedW : w;
    if(weights)
    {
        CpuFpReferenceConvolution::wgrad(
            x, reference, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        if(reflect)
        {
            // The cross-correlation gradient of the reflected filter, reflected back.
            reflectFilter(reference, reflectedW);
        }
    }
    else if(forward)
    {
        CpuFpReferenceConvolution::fprop(x,
                                         filter,
                                         reference,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::dgrad(reference,
                                         filter,
                                         y,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    int64_t taps = 1;
    for(const auto f : shape.filter)
    {
        taps *= f;
    }
    // Three-bf16 multiplies about 2^-16 apart from fp32 per product.
    const float perTerm = named.tf32 ? 4e-5f : 1e-6f;
    int64_t outElements = 1;
    for(const auto e : shape.output())
    {
        outElements *= e;
    }
    const int64_t reduction = weights ? shape.n * outElements : shape.c / shape.groups * taps;
    const float accumulationBound = perTerm * static_cast<float>(reduction);
    const auto* actual = static_cast<const T*>(written.rawHostData());
    Tensor<T>& expectedTensor = reflect && weights ? reflectedW : reference;
    const auto* expected = static_cast<const T*>(expectedTensor.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(written.dims(), [&](const std::vector<int64_t>& index) {
        const auto got = static_cast<float>(actual[offsetOf(index, written.strides())]);
        const auto want = static_cast<float>(expected[offsetOf(index, expectedTensor.strides())]);
        const float tolerance
            = accumulationBound + 2.0f * storageEpsilon<T>() * (std::fabs(want) + 1e-3f);
        if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
        {
            ADD_FAILURE() << "at linear index " << offsetOf(index, written.strides()) << ": got "
                          << got << ", want " << want << ", tolerance " << tolerance;
        }
    });
    EXPECT_EQ(mismatches, 0);
    if(workspace != nullptr)
    {
        (void)hipFree(workspace);
    }
    ++ran;
}

template <typename T>
void runCase(const ConvShape& shape, ConvDirection direction)
{
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    int ran = 0;
    for(const auto& named : configs(direction))
    {
        runConfig<T>(shape, direction, named, ran);
        if(::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped())
        {
            return;
        }
    }
    // Every case has a form on every matrix-core device for every dtype, and fp32 has the FMA form
    // everywhere; a 16-bit case on a device without matrix cores runs none.
    const auto arch = currentDeviceProperties().gcnArchName;
    const bool matrix = arch.rfind("gfx90a", 0) == 0 || arch.rfind("gfx94", 0) == 0
                        || arch.rfind("gfx95", 0) == 0 || arch.rfind("gfx11", 0) == 0
                        || arch.rfind("gfx12", 0) == 0;
    const bool rdna = arch.rfind("gfx11", 0) == 0 || arch.rfind("gfx12", 0) == 0;
    const int64_t cg = shape.c / shape.groups;
    const bool wideFp32OnRdna = cg > 16 && dataTypeOf<T>() == DataType::FLOAT && rdna;
    // Backward weights: wide groups up to 32 on MFMA only.
    const bool wrwUnserved
        = direction == ConvDirection::BACKWARD_WEIGHTS && cg > 16 && (cg > 32 || rdna);
    if(wrwUnserved)
    {
        return;
    }
    if((matrix || dataTypeOf<T>() == DataType::FLOAT) && !wideFp32OnRdna)
    {
        EXPECT_GT(ran, 0) << "no config ran";
    }
}

std::string directionTag(ConvDirection direction)
{
    if(direction == ConvDirection::FORWARD)
    {
        return "FWD";
    }
    return direction == ConvDirection::BACKWARD_DATA ? "BWD" : "WRW";
}

class TestGpuJitkcConvGroup : public ::testing::TestWithParam<std::tuple<DeviceCase, ConvDirection>>
{
};

TEST_P(TestGpuJitkcConvGroup, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvGroup, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvGroup, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvGroup,
                         ::testing::Combine(::testing::ValuesIn(deviceCases()),
                                            ::testing::Values(ConvDirection::FORWARD,
                                                              ConvDirection::BACKWARD_DATA,
                                                              ConvDirection::BACKWARD_WEIGHTS)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name + "_"
                                    + directionTag(std::get<1>(info.param));
                         });

namespace sibling = jitkc_conv_sibling_test;

/// A three-bf16 sibling on a 3x3 unit-stride channels-last f32 graph of 32 channels a group (the
/// wide form, the only one the siblings ship). The catalogs leave the filter and stride classes to
/// the graph; they are fixed here. Must run on gfx90a, gfx942 and gfx950 (every sibling ships
/// there); elsewhere a device without a config skips.
void runGroupTf32(const std::string& dir, ConvDirection direction)
{
    sibling::SiblingCase c;
    c.family = "group";
    c.kernelDirectory = dir == "wrw" ? "conv_group_wrw" : "conv_group";
    c.name = "conv_group_" + dir + "_tf32";
    c.direction = direction;
    c.shape = grouped(64, 2, {9, 21}, true);
    if(dir == "wrw")
    {
        c.fixed = {{"stride", 1}};
    }
    else
    {
        c.fixed = {{"t", 1}, {"r", 3}, {"s", 3}, {"stride", 1}};
        if(dir == "bwd")
        {
            c.fixed["dstride"] = 1;
        }
    }
    // Three-bf16 multiplies about 2^-16 apart from fp32 per product (as the cases above).
    c.perTerm = 4e-5f;
    c.mustRunOn = {"gfx90a", "gfx942", "gfx950"};
    sibling::runSibling(c);
}

TEST(TestGpuJitkcConvGroupTf32, ForwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    runGroupTf32("fwd", ConvDirection::FORWARD);
}

TEST(TestGpuJitkcConvGroupTf32, BackwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    runGroupTf32("bwd", ConvDirection::BACKWARD_DATA);
}

TEST(TestGpuJitkcConvGroupTf32, WeightsThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    runGroupTf32("wrw", ConvDirection::BACKWARD_WEIGHTS);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
