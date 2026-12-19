// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/winograd/JitkcConvWinograd.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvWinogradFused.cpp
 * @brief jitkc:conv_winograd_fwd, jitkc:conv_winograd_fwd_bf16 and jitkc:conv_winograd_fwd_f43 with a
 *        fused pointwise epilogue on the device, through each engine's own match, plan, workspace
 *        query, prepare (JIT of every stage, the one that writes y with the fusion request) and
 *        launch: bias, scale, residual (per-element, in the other layout), device and constant
 *        scalars, clipped relu and smooth activations; f32 and f16 (the exact engine), bf16 (the
 *        _bf16 sibling), f32 F(4,3) (the _f43 sibling); NCHW and NHWC, groups, stride 2. Per case
 *        the first catalog config of each variant the device admits runs one of the chains (in
 *        rotation, so every chain meets every variant across the cases), and the llc plan with a
 *        forced small cache runs the residual chain over batch slices (each slice's launch reads
 *        the per-element operand at its own images). Against the CPU convolution in f32 and an f64
 *        chain, within the original's Winograd bound (the largest sum of |products| within the
 *        tile's reach times the bound for the dtype and tile) passed through the chain. A relaunch
 *        over a scrambled workspace is bit-identical.
 *
 * Without JITKC_WORKER_PATH the cases skip when the compile is unavailable; with it set, a failed
 * compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv_test::ConvShape;
using jitkc_conv_test::W_UID;
using jitkc_conv_test::X_UID;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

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

/// The unit roundoff of the stored element type.
template <typename T>
double storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1.2e-7;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 9.8e-4;
    }
    else
    {
        return 7.9e-3;
    }
}

/// Calls @p visit with every multi-index of @p dims, last axis fastest.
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

struct FusedCase
{
    std::string name;
    std::vector<Step> steps;
};

/// Bias + relu; scale, a residual in the other layout and a clipped leaky relu; a device scalar,
/// a reversed constant and smooth activations.
std::vector<FusedCase> chains()
{
    std::vector<FusedCase> cases;
    cases.push_back({"BiasRelu", {bias(), relu()}});
    auto zOther = residual();
    zOther.otherLayout = true;
    cases.push_back({"ScaleResidualClippedRelu", {scale(), zOther, relu(-1.0F, 6.0F, 0.1F)}});
    auto sub = binary(PointwiseMode::SUB, OperandKind::CONSTANT);
    sub.value = 0.25F;
    sub.operandFirst = true;
    Step swish = unary(PointwiseMode::SWISH_FWD);
    swish.swishBeta = 1.5F;
    cases.push_back({"ScalarsAndActivations",
                     {binary(PointwiseMode::ADD, OperandKind::DEVICE_SCALAR),
                      sub,
                      swish,
                      unary(PointwiseMode::GELU_APPROX_TANH_FWD),
                      unary(PointwiseMode::SIGMOID_FWD)}});
    return cases;
}

std::filesystem::path winogradDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto dir = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "winograd" / "kernels"
               / "conv_winograd";
    if(std::filesystem::is_regular_file(dir / "conv_winograd_fwd.jitkcd.json"))
    {
        return dir;
    }
#endif
    return {};
}

PackSymbols winogradPack(const std::string& name)
{
    // PackSymbols holds views: the names live as long as the process.
    static std::map<std::string, std::array<std::string, 5>> s_names;
    auto& n = s_names[name];
    if(n[0].empty())
    {
        n = {"jitkc:" + name,
             "jitkc." + name + ".graph_match",
             "jitkc." + name + ".kernel_match",
             "jitkc." + name + ".score",
             "jitkc." + name + ".dispatch"};
    }
    return {n[0],
            n[1],
            "",
            n[2],
            n[3],
            n[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

KernelDefinition winogradKernel(const std::string& name, const nlohmann::json& entry)
{
    KernelDefinition kernel;
    kernel.name = name + "." + entry.dump();
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    for(const auto& [key, value] : entry.items())
    {
        if(value.is_string())
        {
            kernel.metadata[key] = value.get<std::string>();
        }
        else
        {
            kernel.metadata[key] = value.get<int64_t>();
        }
    }
    const nlohmann::json aux
        = {{"conv_copy_strided",
            "../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json"},
           {"conv_transpose", "../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json"}};
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = aux.dump();
    kernel.originDirectory = winogradDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

/// The descriptor's catalog entries; the direction knob (one value) is added where an entry
/// leaves it out.
std::vector<nlohmann::json> catalog(const std::string& name)
{
    std::ifstream in(winogradDirectory() / (name + ".jitkcd.json"));
    const auto d = nlohmann::json::parse(in);
    std::string direction;
    for(const auto& k : d["knobs"])
    {
        if(k["name"] == "direction")
        {
            direction = k["values"][0];
        }
    }
    std::vector<nlohmann::json> out;
    for(auto entry : d["hipdnn"]["catalog"])
    {
        entry["direction"] = direction;
        out.push_back(entry);
    }
    return out;
}

/// The original's relative Winograd bound for the dtype and output tile m.
template <typename T>
double winogradBound(int64_t m)
{
    if constexpr(std::is_same_v<T, float>)
    {
        return m == 4 ? 5e-5 : 1e-5;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 2e-3;
    }
    else
    {
        return 1.6e-2;
    }
}

/// The largest |x| * |w| convolution value within @p reach of each output (forEachIndex order).
std::vector<double> tileMagnitudes(Tensor<float>& magnitude, int64_t reach)
{
    const auto& dims = magnitude.dims();
    const auto* data = static_cast<const float*>(magnitude.rawHostData());
    std::vector<double> result;
    forEachIndex(dims, [&](const std::vector<int64_t>& index) {
        double largest = 0.0;
        for(int64_t dh = -reach; dh <= reach; ++dh)
        {
            for(int64_t dw = -reach; dw <= reach; ++dw)
            {
                auto neighbour = index;
                neighbour[2] += dh;
                neighbour[3] += dw;
                if(neighbour[2] < 0 || neighbour[2] >= dims[2] || neighbour[3] < 0
                   || neighbour[3] >= dims[3])
                {
                    continue;
                }
                largest = std::max(
                    largest, static_cast<double>(data[offsetOf(neighbour, magnitude.strides())]));
            }
        }
        result.push_back(largest);
    });
    return result;
}

/// |t|, element by element.
template <typename T>
void absoluteValues(Tensor<T>& source, Tensor<T>& target)
{
    const auto* from = static_cast<const T*>(source.rawHostData());
    auto* to = static_cast<T*>(target.rawHostData());
    forEachIndex(source.dims(), [&](const std::vector<int64_t>& index) {
        const auto v = static_cast<float>(from[offsetOf(index, source.strides())]);
        to[offsetOf(index, target.strides())] = static_cast<T>(std::fabs(v));
    });
    target.markHostModified();
}

ConvShape shapeOf(std::vector<int64_t> input, int64_t c, int64_t k, bool channelsLast)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.stride = {1, 1};
    shape.dilation = {1, 1};
    shape.channelsLast = channelsLast;
    return shape;
}

/// TestGpuJitkcConvWinograd.cpp's classes: NCHW, NHWC, grouped NHWC, stride-2 NCHW.
std::vector<ConvShape> shapes()
{
    std::vector<ConvShape> out;
    out.push_back(shapeOf({13, 15}, 24, 40, false));
    out.push_back(shapeOf({12, 11}, 32, 24, true));
    auto groups = shapeOf({9, 10}, 24, 16, true);
    groups.groups = 4;
    out.push_back(groups);
    auto strided = shapeOf({14, 13}, 12, 20, false);
    strided.stride = {2, 2};
    out.push_back(strided);
    return out;
}

/// The outcome of one fused run.
enum class Outcome
{
    RAN,
    DECLINED, ///< the engine's kernel matcher declined the UKD for the fused graph
    NO_JIT, ///< the compile is unavailable here (skip)
};

/// Runs @p fused on @p shapeIn with @p kernel through @p pack, against the f32 CPU convolution and
/// an f64 chain: @p relative is the Winograd bound relative to the tile's |x| * |w| sums.
template <typename T>
Outcome runFused(const PackSymbols& pack,
                 const ConvShape& shapeIn,
                 const FusedCase& fused,
                 const KernelDefinition& kernel,
                 double relative)
{
    auto shape = shapeIn;
    shape.dataType = dataTypeOf<T>();
    auto steps = fused.steps;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    if(!bound.has_value())
    {
        return Outcome::RAN;
    }
    if(!matchesKernel(pack, fixture.context(), kernel, *bound))
    {
        return Outcome::DECLINED;
    }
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
            return Outcome::NO_JIT;
        }
        ADD_FAILURE() << kernel.name << ": prepare: " << e.what();
        return Outcome::RAN;
    }
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    void* workspace = nullptr;
    if(workspaceBytes > 0 && hipMalloc(&workspace, workspaceBytes) != hipSuccess)
    {
        ADD_FAILURE() << kernel.name << ": workspace allocation";
        return Outcome::RAN;
    }

    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<T> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<T> y(outSpec.dims, outSpec.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillWithSentinelValue();

    std::vector<std::unique_ptr<Tensor<T>>> operands(steps.size());
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{spec.tensors.back().uid, y.rawDeviceData()}};
    for(size_t i = 0; i < steps.size(); ++i)
    {
        const auto kind = steps[i].operand;
        if(kind == OperandKind::PER_CHANNEL || kind == OperandKind::PER_ELEMENT
           || kind == OperandKind::DEVICE_SCALAR)
        {
            const auto& entry = entryOf(spec, operandUid(i));
            operands[i] = std::make_unique<Tensor<T>>(entry.tensor.dims, entry.tensor.strides);
            operands[i]->fillTensorWithRandomValues(
                -1.0f, 1.0f, SEED + 10 + static_cast<unsigned>(i));
            buffers.push_back({operandUid(i), operands[i]->rawDeviceData()});
        }
    }

    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);
    };
    launch();
    EXPECT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), y, workspace, workspaceBytes))
        << kernel.name;
    y.markDeviceModified();
    if(workspace != nullptr)
    {
        (void)hipFree(workspace);
    }

    Tensor<float> conv(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    // The original's bound: the largest |x| * |w| sum within the tile's reach, times the relative
    // bound for the dtype and tile.
    Tensor<T> absX(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> absW(spec.conv.w.dims, spec.conv.w.strides);
    absoluteValues(x, absX);
    absoluteValues(w, absW);
    Tensor<float> magnitude(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop(
        absX, absW, magnitude, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto scale = tileMagnitudes(magnitude, 3);
    size_t visited = 0;
    const auto* convHost = static_cast<const float*>(conv.rawHostData());
    const auto* actual = static_cast<const T*>(y.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(outSpec.dims, [&](const std::vector<int64_t>& index) {
        auto v = static_cast<double>(convHost[offsetOf(index, outSpec.strides)]);
        for(size_t i = 0; i < steps.size(); ++i)
        {
            auto input = static_cast<double>(steps[i].value);
            if(operands[i] != nullptr)
            {
                const auto& entry = entryOf(spec, operandUid(i));
                std::vector<int64_t> at(index.size(), 0);
                for(size_t a = 0; a < index.size(); ++a)
                {
                    at[a] = entry.tensor.dims[a] == 1 ? 0 : index[a];
                }
                const auto* data = static_cast<const T*>(operands[i]->rawHostData());
                input = static_cast<double>(
                    static_cast<float>(data[offsetOf(at, entry.tensor.strides)]));
            }
            v = applyStep(steps[i], v, input);
        }
        const auto got
            = static_cast<double>(static_cast<float>(actual[offsetOf(index, outSpec.strides)]));
        // The convolution's bound passes through the chain (slope at most about 1.1 for these
        // steps), then the chain's own f32 work and the one rounding at the store.
        const double tolerance
            = 1.1 * relative * scale[visited++] + 3.0 * storageEpsilon<T>() * (1.0 + std::fabs(v));
        if(!(std::fabs(got - v) <= tolerance) && ++mismatches <= 3)
        {
            ADD_FAILURE() << kernel.name << " at offset " << offsetOf(index, outSpec.strides)
                          << ": " << got << " vs " << v << ", tolerance " << tolerance;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
    return Outcome::RAN;
}

void skipTest(const std::string& why)
{
    GTEST_SKIP() << why;
}

/// Runs @p name's first admitted config of @p variant (llc: the llc plan) with @p fused on @p shape;
/// false when no config of that kind serves the case.
template <typename T>
bool runVariant(const std::string& name,
                const ConvShape& shape,
                const std::string& variant,
                bool llc,
                const FusedCase& fused)
{
    const auto pack = winogradPack(name);
    for(const auto& entry : catalog(name))
    {
        // "coop16": the cooperative variant's 16-bin layout (bins 16).
        const bool bins16 = variant == "coop16";
        if(entry["variant"] != (bins16 ? std::string("coop") : variant)
           || (entry["variant"] == "coop" && (entry.value("bins", 0) == 16) != bins16)
           || (entry.value("llc", 0) == 1) != llc)
        {
            continue;
        }
        const auto kernel = winogradKernel(name, entry);
        const auto outcome
            = runFused<T>(pack, shape, fused, kernel, winogradBound<T>(kernel.getIntMetadata("m")));
        if(outcome == Outcome::NO_JIT)
        {
            skipTest("JIT unavailable here (set JITKC_WORKER_PATH)");
            return false;
        }
        if(outcome == Outcome::RAN)
        {
            return true;
        }
    }
    return false;
}

template <typename T>
void runAll(const std::string& name, bool strideOne)
{
    SKIP_IF_NO_DEVICES();
    if(winogradDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto all = chains();
    const std::vector<std::string> variants{
        "multipass", "fused", "coop", "coop16", "sreg", "wmma", "wreg"};
    std::set<std::string> ranChains;
    std::set<std::string> ranVariants;
    const auto cases = shapes();
    for(size_t s = 0; s < cases.size(); ++s)
    {
        const auto& shape = cases[s];
        if(strideOne && shape.stride[0] != 1)
        {
            continue;
        }
        for(size_t v = 0; v < variants.size(); ++v)
        {
            const auto& fused = all[(v + s) % all.size()];
            SCOPED_TRACE(name + " " + variants[v] + " " + fused.name + " case "
                         + std::to_string(s));
            if(runVariant<T>(name, shape, variants[v], false, fused))
            {
                ranChains.insert(fused.name);
                ranVariants.insert(variants[v]);
            }
            if(::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped())
            {
                return;
            }
        }
        {
            // The llc plan slices the batch: each slice's launch writes y for its own images.
            SCOPED_TRACE(name + " llc " + all[1].name + " case " + std::to_string(s));
            // NOLINTNEXTLINE(concurrency-mt-unsafe) -- single-threaded test
            setenv(jitkc_conv::WINOGRAD_LLC_ENV, "20000", 1);
            if(runVariant<T>(name, shape, "multipass", true, all[1]))
            {
                ranChains.insert(all[1].name);
                ranVariants.insert("llc");
            }
            // NOLINTNEXTLINE(concurrency-mt-unsafe) -- single-threaded test
            unsetenv(jitkc_conv::WINOGRAD_LLC_ENV);
            if(::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped())
            {
                return;
            }
        }
    }
    EXPECT_FALSE(ranVariants.empty()) << "no catalog config of " << name << " ran a fused case";
    if(ranVariants.count("multipass") != 0)
    {
        EXPECT_EQ(ranChains.size(), all.size()) << "a chain ran on no variant";
    }
}

TEST(TestGpuJitkcConvWinogradFused, Float)
{
    runAll<float>("conv_winograd_fwd", false);
}

TEST(TestGpuJitkcConvWinogradFused, Half)
{
    runAll<Half>("conv_winograd_fwd", false);
}

TEST(TestGpuJitkcConvWinogradFused, BFloat16)
{
    runAll<BFloat16>("conv_winograd_fwd_bf16", false);
}

TEST(TestGpuJitkcConvWinogradFused, FloatF43)
{
    runAll<float>("conv_winograd_fwd_f43", true);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
