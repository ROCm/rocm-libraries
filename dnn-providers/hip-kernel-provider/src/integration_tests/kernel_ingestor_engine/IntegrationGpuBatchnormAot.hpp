// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/BatchnormAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributesVarianceExt.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"
#include "ScopedPluginLogCapture.hpp"

/// @file IntegrationGpuBatchnormAot.hpp
/// The GPU suites of the gfx950 batchnorm AOT-instance engines (hipkernel:Gfx950BatchnormInferAot,
/// hipkernel:Gfx950BatchnormFwdTrainAot, hipkernel:Gfx950BatchnormBwdAot), shared: a batchnorm
/// graph built through the frontend (any of the node types and operand forms the engines serve,
/// at a rank-3, 4 or 5 activation in either layout), the exact engine pinned through
/// create_execution_plan_ext, and every output compared with the CPU reference executor. A case
/// runs the engine's own default pick, then each kernel_family the engine ships pinned in turn
/// (a family that cannot serve the problem is not offered a plan, which is how the catalog says
/// so). Each engine's file supplies its Traits -- the engine, its families and its cases -- and
/// instantiates BatchnormAotHarness's suites.
namespace hip_kernel_provider::kernel_ingestor_engine::integration::batchnorm_aot_test
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_test_sdk::utilities;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

inline constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
inline constexpr const char* GEOM_RANK_KNOB = "geom_rank";

/// How a graph spells its operands. Inference: the inverse-std node or the variance + epsilon
/// node. Forward training: running statistics and the saved pair in each combination.
/// Backward: both saved statistics or none (recomputed from X); the frontend refuses a node with
/// only one of them, so no engine sees it.
enum class Form
{
    INFER_INV_VARIANCE,
    INFER_VARIANCE_EPSILON,
    TRAIN_RUNNING_SAVED,
    TRAIN_RUNNING,
    TRAIN_SAVED,
    TRAIN_PLAIN,
    BWD_SAVED,
    BWD_NOT_SAVED,
};

inline bool isInference(Form form)
{
    return form == Form::INFER_INV_VARIANCE || form == Form::INFER_VARIANCE_EPSILON;
}

inline bool isTraining(Form form)
{
    return form == Form::TRAIN_RUNNING_SAVED || form == Form::TRAIN_RUNNING
           || form == Form::TRAIN_SAVED || form == Form::TRAIN_PLAIN;
}

inline bool isBackward(Form form)
{
    return !isInference(form) && !isTraining(form);
}

/// One graph and what to do with it.
struct BnCase
{
    std::string name;
    Form form = Form::INFER_INV_VARIANCE;
    DataType io = DataType::FLOAT;
    /// Y (forward) or dY (backward): the same as io, or FLOAT beside a 16-bit io.
    DataType out = DataType::FLOAT;
    bool channelsLast = false;
    /// N, C, then one to three spatial extents.
    std::vector<int64_t> dims;
    /// The co-resident CTA capacity the read-once kernels are planned with through the plugin's
    /// test seam (0: the device's own occupancy).
    int64_t residentCtas = 0;
    /// Kernel families that must serve this problem (each pinned plan must be offered and run);
    /// any other family is run when it is offered.
    std::vector<std::string> mustServe;
    /// Tolerance multiplier for a tiny reduction (a mean over a handful of values).
    float looseness = 1.0F;
    /// The activations' strides when they are not the packed ones (a case the engines refuse).
    std::vector<int64_t> activationStridesOverride;
    /// Epsilon and momentum supplied at execute (host scalars) instead of baked into the graph.
    bool runtimeScalars = false;
    /// The baked epsilon and momentum.
    double epsilon = 1e-5;
    double momentum = 0.1;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
inline void PrintTo(const BnCase& testCase, std::ostream* stream)
{
    *stream << testCase.name;
}

inline std::string dtypeToken(DataType dtype)
{
    switch(dtype)
    {
    case DataType::HALF:
        return "Fp16";
    case DataType::BFLOAT16:
        return "Bf16";
    default:
        return "Fp32";
    }
}

/// A case's name: shape, layout, dtypes (and the output dtype when mixed).
inline std::string caseName(const std::string& stem,
                            const std::vector<int64_t>& dims,
                            bool channelsLast,
                            DataType io,
                            DataType out)
{
    std::string name = stem + "_";
    for(size_t i = 0; i < dims.size(); ++i)
    {
        name += (i == 0 ? "" : "x") + std::to_string(dims[i]);
    }
    name += channelsLast ? "_Cl_" : "_Cf_";
    name += dtypeToken(io);
    if(out != io)
    {
        name += "ToFp32";
    }
    return name;
}

/// The strides of an activation: channel-first packed, or channels-last (N, spatial..., C).
inline std::vector<int64_t> activationStrides(const std::vector<int64_t>& dims, bool channelsLast)
{
    const size_t rank = dims.size();
    std::vector<size_t> order;
    if(channelsLast)
    {
        order.push_back(0);
        for(size_t axis = 2; axis < rank; ++axis)
        {
            order.push_back(axis);
        }
        order.push_back(1);
    }
    else
    {
        for(size_t axis = 0; axis < rank; ++axis)
        {
            order.push_back(axis);
        }
    }
    std::vector<int64_t> strides(rank, 1);
    int64_t extent = 1;
    for(size_t i = rank; i-- > 0;)
    {
        strides[order[i]] = extent;
        extent *= dims[order[i]];
    }
    return strides;
}

/// A per-channel operand's dims [1, C, 1, ...] and strides, the C values contiguous.
inline std::vector<int64_t> channelDims(const std::vector<int64_t>& dims)
{
    std::vector<int64_t> shape(dims.size(), 1);
    shape[1] = dims[1];
    return shape;
}

inline std::vector<int64_t> channelStrides(const std::vector<int64_t>& dims, bool channelsLast)
{
    const int64_t c = dims[1];
    std::vector<int64_t> strides(dims.size(), channelsLast ? c : 1);
    strides[0] = c;
    strides[1] = 1;
    return strides;
}

/// The graph of a case and the tensors the fill must keep positive (variances).
struct BuiltGraph
{
    std::shared_ptr<Graph> graph;
    std::set<int64_t> positiveUids;
};

inline std::shared_ptr<TensorAttributes> makeTensor(int64_t uid,
                                                    const std::string& name,
                                                    const std::vector<int64_t>& dims,
                                                    const std::vector<int64_t>& strides,
                                                    DataType dtype)
{
    auto tensor = std::make_shared<TensorAttributes>();
    tensor->set_uid(uid).set_name(name).set_dim(dims).set_stride(strides).set_data_type(dtype);
    return tensor;
}

/// Makes @p tensor a graph output with the dims, strides and dtype the node leaves unset.
inline void asOutput(const std::shared_ptr<TensorAttributes>& tensor,
                     int64_t uid,
                     const std::string& name,
                     const std::vector<int64_t>& dims,
                     const std::vector<int64_t>& strides,
                     DataType dtype)
{
    tensor->set_uid(uid)
        .set_name(name)
        .set_dim(dims)
        .set_stride(strides)
        .set_data_type(dtype)
        .set_output(true);
}

/// A scalar operand: @p v baked into the graph, or (@p runtime) an f32 the execute supplies.
inline std::shared_ptr<TensorAttributes>
    scalarTensor(int64_t uid, const std::string& name, double v, bool runtime = false)
{
    if(runtime)
    {
        auto tensor = std::make_shared<TensorAttributes>();
        tensor->set_uid(uid).set_name(name).set_dim({1}).set_stride({1}).set_data_type(
            DataType::FLOAT);
        tensor->set_as_runtime_parameter();
        return tensor;
    }
    auto tensor = std::make_shared<TensorAttributes>(v);
    tensor->set_uid(uid).set_name(name);
    return tensor;
}

/// The uid of each role, the same in every form.
inline constexpr int64_t UID_X = 1;
inline constexpr int64_t UID_SCALE = 2;
inline constexpr int64_t UID_BIAS = 3;
inline constexpr int64_t UID_MEAN = 4;
inline constexpr int64_t UID_STAT = 5;
inline constexpr int64_t UID_EPSILON = 6;
inline constexpr int64_t UID_PREV_MEAN = 7;
inline constexpr int64_t UID_PREV_VARIANCE = 8;
inline constexpr int64_t UID_MOMENTUM = 9;
inline constexpr int64_t UID_DY = 10;
inline constexpr int64_t UID_OUT0 = 20;
inline constexpr int64_t UID_OUT1 = 21;
inline constexpr int64_t UID_OUT2 = 22;
inline constexpr int64_t UID_OUT3 = 23;
inline constexpr int64_t UID_OUT4 = 24;

/// The graph of @p testCase. Stat tensors are f32 [1, C, 1, ...], contiguous in C.
inline BuiltGraph buildBatchnormGraph(const BnCase& testCase)
{
    BuiltGraph built;
    built.graph = std::make_shared<Graph>();
    auto& graph = *built.graph;
    graph.set_name(testCase.name)
        .set_io_data_type(testCase.io)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto& dims = testCase.dims;
    const auto strides = testCase.activationStridesOverride.empty()
                             ? activationStrides(dims, testCase.channelsLast)
                             : testCase.activationStridesOverride;
    const auto cDims = channelDims(dims);
    const auto cStrides = channelStrides(dims, testCase.channelsLast);
    const auto f32 = DataType::FLOAT;
    const auto form = testCase.form;

    // Each role keeps its uid in every form.
    const auto x = makeTensor(UID_X, "X", dims, strides, testCase.io);
    const auto scale = makeTensor(UID_SCALE, "scale", cDims, cStrides, f32);

    if(isInference(form))
    {
        const auto bias = makeTensor(UID_BIAS, "bias", cDims, cStrides, f32);
        const auto mean = makeTensor(UID_MEAN, "mean", cDims, cStrides, f32);
        const auto stat = makeTensor(UID_STAT, "stat", cDims, cStrides, f32);
        built.positiveUids.insert(stat->get_uid());
        std::shared_ptr<TensorAttributes> y;
        if(form == Form::INFER_INV_VARIANCE)
        {
            y = graph.batchnorm_inference(
                x, mean, stat, scale, bias, BatchnormInferenceAttributes());
        }
        else
        {
            const auto epsilon
                = scalarTensor(UID_EPSILON, "epsilon", testCase.epsilon, testCase.runtimeScalars);
            y = graph.batchnorm_inference_variance_ext(
                x, mean, stat, scale, bias, epsilon, BatchnormInferenceAttributesVarianceExt());
        }
        asOutput(y, UID_OUT0, "Y", dims, strides, testCase.out);
    }
    else if(isTraining(form))
    {
        const auto bias = makeTensor(UID_BIAS, "bias", cDims, cStrides, f32);
        BatchnormAttributes attributes;
        attributes.set_epsilon(
            scalarTensor(UID_EPSILON, "epsilon", testCase.epsilon, testCase.runtimeScalars));
        const bool running = form == Form::TRAIN_RUNNING_SAVED || form == Form::TRAIN_RUNNING;
        const bool saved = form == Form::TRAIN_RUNNING_SAVED || form == Form::TRAIN_SAVED;
        if(running)
        {
            const auto prevMean
                = makeTensor(UID_PREV_MEAN, "prev_running_mean", cDims, cStrides, f32);
            const auto prevVariance
                = makeTensor(UID_PREV_VARIANCE, "prev_running_variance", cDims, cStrides, f32);
            built.positiveUids.insert(prevVariance->get_uid());
            attributes.set_previous_running_stats(
                prevMean,
                prevVariance,
                scalarTensor(UID_MOMENTUM, "momentum", testCase.momentum, testCase.runtimeScalars));
        }
        const auto outputs = graph.batchnorm(x, scale, bias, attributes);
        asOutput(outputs[0], UID_OUT0, "Y", dims, strides, testCase.out);
        if(saved)
        {
            asOutput(outputs[1], UID_OUT1, "saved_mean", cDims, cStrides, f32);
            asOutput(outputs[2], UID_OUT2, "saved_inv_variance", cDims, cStrides, f32);
        }
        else
        {
            // Both left virtual: the saved pair is not requested.
            outputs[1]->set_uid(UID_OUT1).set_dim(cDims).set_stride(cStrides).set_data_type(f32);
            outputs[2]->set_uid(UID_OUT2).set_dim(cDims).set_stride(cStrides).set_data_type(f32);
        }
        if(running)
        {
            asOutput(outputs[3], UID_OUT3, "next_running_mean", cDims, cStrides, f32);
            asOutput(outputs[4], UID_OUT4, "next_running_variance", cDims, cStrides, f32);
        }
    }
    else
    {
        const auto dy = makeTensor(UID_DY, "dY", dims, strides, testCase.out);
        BatchnormBackwardAttributes attributes;
        if(form == Form::BWD_SAVED)
        {
            attributes.set_mean(makeTensor(UID_MEAN, "mean", cDims, cStrides, f32));
            const auto invVariance = makeTensor(UID_STAT, "inv_variance", cDims, cStrides, f32);
            built.positiveUids.insert(invVariance->get_uid());
            attributes.set_inv_variance(invVariance);
        }
        const auto outputs = graph.batchnorm_backward(dy, x, scale, attributes);
        asOutput(outputs[0], UID_OUT0, "dX", dims, strides, testCase.io);
        asOutput(outputs[1], UID_OUT1, "dscale", cDims, cStrides, f32);
        asOutput(outputs[2], UID_OUT2, "dbias", cDims, cStrides, f32);
    }
    return built;
}

/// Y / dX tolerance by output dtype for each operation; the statistics are f32 and are held to
/// the f32 one. A tiny reduction (@p looseness) amplifies the cancellation of the mean.
inline float outputTolerance(const BnCase& testCase, DataType dtype)
{
    float base = 0.0F;
    switch(dtype)
    {
    case DataType::HALF:
        base = isInference(testCase.form) ? 2e-3F : 1.5e-2F;
        break;
    case DataType::BFLOAT16:
        base = isInference(testCase.form) ? 1.6e-2F : 3e-2F;
        break;
    default:
        base = isInference(testCase.form) ? 1e-3F : 4e-3F;
        break;
    }
    return base * testCase.looseness;
}

/// The harness a batchnorm engine's file instantiates. Traits supplies ENGINE_NAME, ARCH,
/// CACHE_TAG and families() (the engine's kernel_family values).
template <typename Traits>
class BatchnormAotHarness : public ServedEngineHarness<BnCase>
{
protected:
    BatchnormAotHarness()
        : ServedEngineHarness<BnCase>(ServedEngine{Traits::ENGINE_NAME, Traits::ARCH},
                                      Traits::CACHE_TAG)
    {
    }

    void TearDown() override
    {
        // A case that forced a capacity must not leave it for the next. A skipped case (no
        // device, or the engine does not ship for it) forced none.
        if(!::testing::Test::IsSkipped())
        {
            EXPECT_EQ(detail::setProviderBatchnormResidentCtas(0), "");
        }
        ServedEngineHarness<BnCase>::TearDown();
    }

    /// The engines keep no state across executions: every workspace region a kernel reads
    /// before writing it is zeroed by the plan itself. 0xFF bytes are NaN in the f32 regions
    /// and -1 in the i32 exchange counters, so a plan that read stale workspace fails the
    /// comparison or its read-once exchange.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        ASSERT_EQ(hipMemset(workspace, 0xFF, bytes), hipSuccess);
    }

    /// Random in [-1, 1], variances in [0.5, 1.5]: every operand the node reads as a variance
    /// (or its inverse std) must stay positive for the CPU reference to be finite.
    void initializeBundle(const Graph& /*graph*/,
                          GraphTensorBundle& bundle,
                          unsigned int seed) override
    {
        for(const auto& tensorPair : bundle.tensors)
        {
            const bool positive = _positive.count(tensorPair.first) > 0;
            bundle.randomizeTensor(tensorPair.first,
                                   positive ? 0.5F : -1.0F,
                                   positive ? 1.5F : 1.0F,
                                   seed + static_cast<unsigned int>(tensorPair.first));
        }
    }

    /// The knob ordinal of @p family: the engine numbers a string field's values by their sorted
    /// order over its whole catalog.
    int64_t familyOrdinal(const std::string& family) const
    {
        std::set<std::string> families;
        detail::forEachServedKernel(
            ServedEngine{Traits::ENGINE_NAME, Traits::ARCH}, [&](const auto& kernel) {
                families.insert(std::get<std::string>(kernel.metadata.at(KERNEL_FAMILY_KNOB)));
            });
        EXPECT_EQ(families.count(family), 1U) << family << " is not a family of the catalog";
        return static_cast<int64_t>(std::distance(families.begin(), families.find(family)));
    }

    /// The graph's plan on this engine with @p knobs; the error text of the first failing
    /// stage, empty on success.
    std::string tryBuild(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        auto result = graph.build_operation_graph(this->_handle);
        if(result.code != ErrorCode::OK)
        {
            return "build_operation_graph: " + result.err_msg;
        }
        std::vector<int64_t> engineIds;
        result = graph.get_ranked_engine_ids(engineIds);
        if(result.code != ErrorCode::OK)
        {
            return "get_ranked_engine_ids: " + result.err_msg;
        }
        if(std::find(engineIds.begin(), engineIds.end(), engineId()) == engineIds.end())
        {
            return std::string("the plugin did not offer ") + Traits::ENGINE_NAME;
        }
        // Hard selection: a preferred-engine hint can fall back silently to another provider.
        result = graph.create_execution_plan_ext(engineId(), knobs);
        if(result.code != ErrorCode::OK)
        {
            return "create_execution_plan_ext: " + result.err_msg;
        }
        result = graph.check_support();
        if(result.code != ErrorCode::OK)
        {
            return "check_support: " + result.err_msg;
        }
        result = graph.build_plans();
        if(result.code != ErrorCode::OK)
        {
            return "build_plans: " + result.err_msg;
        }
        int64_t selected = 0;
        result = graph.get_execution_plan_engine_id(selected);
        if(result.code != ErrorCode::OK || selected != engineId())
        {
            return std::string("the plan's engine is not ") + Traits::ENGINE_NAME;
        }
        return {};
    }

    /// Executes the built plan and compares every output with the CPU reference.
    void executeAndCompare(const BnCase& testCase, BuiltGraph& built, unsigned int seed)
    {
        _positive = built.positiveUids;
        test_utilities::GraphVerificationContext context(*built.graph);
        built.graph->visit([&](const INode& node) {
            for(const auto& attributes : node.getNodeOutputTensorAttributes())
            {
                if(!attributes->get_is_virtual())
                {
                    // Statistics and f32 outputs of a 16-bit graph are f32 reductions.
                    const float tolerance = outputTolerance(testCase, attributes->get_data_type());
                    registerValidator(context, attributes, tolerance, tolerance);
                }
            }
        });
        ASSERT_NO_FATAL_FAILURE(verifyBuiltGraph(context, seed));
    }

    /// The kernel_family of the shipped kernel with @p id (the selection line's spelling), or empty.
    std::string familyOfKernel(const std::string& id) const
    {
        std::string family;
        detail::forEachServedKernel(
            ServedEngine{Traits::ENGINE_NAME, Traits::ARCH}, [&](const auto& kernel) {
                if(ingestor::toString(kernel.id) == id)
                {
                    family = std::get<std::string>(kernel.metadata.at(KERNEL_FAMILY_KNOB));
                }
            });
        return family;
    }

    /// One plan of @p testCase (pinned to @p family when not empty): the outcome is empty when
    /// the plan ran and matched the CPU reference, otherwise the refusal. @p selected receives
    /// the kernel the plan was built with.
    std::string runPlan(const BnCase& testCase,
                        const std::string& family,
                        unsigned int seed,
                        IsolatedLogRecorder& recorder,
                        std::string& selected,
                        int64_t geomRank = -1)
    {
        auto built = buildBatchnormGraph(testCase);
        std::vector<KnobSetting> knobs;
        if(!family.empty())
        {
            knobs.emplace_back(KERNEL_FAMILY_KNOB, familyOrdinal(family));
        }
        if(geomRank >= 0)
        {
            knobs.emplace_back(GEOM_RANK_KNOB, geomRank);
        }
        recorder.clearLogs();
        auto error = tryBuild(*built.graph, knobs);
        if(!error.empty())
        {
            return error;
        }
        selected
            = detail::selectedKernelId(ServedEngine{Traits::ENGINE_NAME, Traits::ARCH}, recorder)
                  .value_or("");
        executeAndCompare(testCase, built, seed);
        return {};
    }

    /// The suite body: the default pick, then every family, each run against the CPU reference.
    /// A pinned plan is built with a kernel of the pinned family.
    void defaultPickAndEveryFamilyMatchCpuReference(const BnCase& testCase)
    {
        ASSERT_EQ(detail::setProviderBatchnormResidentCtas(testCase.residentCtas), "");
        {
            const auto built = buildBatchnormGraph(testCase);
            ASSERT_NO_FATAL_FAILURE(buildOperationGraphTheEngineOffersToServe(*built.graph));
        }
        const ScopedPluginLogCapture capture(this);
        std::string selected;
        const auto defaultError = runPlan(testCase, {}, 11, capture.recorder(), selected);
        ASSERT_TRUE(defaultError.empty()) << "default pick: " << defaultError;
        ASSERT_FALSE(HasFailure()) << "default pick";
        ASSERT_FALSE(selected.empty()) << "the engine's selection line is missing";
        const auto defaultFamily = familyOfKernel(selected);
        EXPECT_FALSE(defaultFamily.empty()) << selected << " is no kernel of the shipped catalog";
        std::cout << "BN_SERVED " << testCase.name << " default " << defaultFamily << " "
                  << selected << '\n';

        for(const auto& family : Traits::families())
        {
            const auto error = runPlan(testCase, family, 23, capture.recorder(), selected);
            ASSERT_FALSE(HasFailure()) << "family " << family;
            const bool required
                = std::find(testCase.mustServe.begin(), testCase.mustServe.end(), family)
                  != testCase.mustServe.end();
            if(!error.empty())
            {
                EXPECT_FALSE(required)
                    << family << " must serve " << testCase.name << ": " << error;
                std::cout << "BN_REFUSED " << testCase.name << " " << family << " " << error
                          << '\n';
            }
            else
            {
                EXPECT_EQ(familyOfKernel(selected), family)
                    << testCase.name << ": the plan pinned to " << family << " built with "
                    << selected;
                std::cout << "BN_RAN " << testCase.name << " " << family << '\n';
            }
        }

        // The geometry ranks: a split, NHWC or read-once kernel is offered at its three best
        // geometries; each one that serves the case runs to the CPU reference's result. A rank
        // a kernel has no geometry for is refused, not an error.
        for(const auto& family : Traits::families())
        {
            if(family != "split" && family != "nhwc" && family != "ro")
            {
                continue;
            }
            for(int64_t rank = 1; rank < 3; ++rank)
            {
                const auto error
                    = runPlan(testCase, family, 29, capture.recorder(), selected, rank);
                ASSERT_FALSE(HasFailure()) << "family " << family << " rank " << rank;
                if(!error.empty())
                {
                    std::cout << "BN_REFUSED " << testCase.name << " " << family << " rank " << rank
                              << " " << error << '\n';
                    continue;
                }
                EXPECT_EQ(familyOfKernel(selected), family)
                    << testCase.name << ": the plan pinned to " << family << " rank " << rank
                    << " built with " << selected;
                std::cout << "BN_RAN " << testCase.name << " " << family << " rank " << rank
                          << '\n';
            }
        }
    }

    /// Runtime scalars and the launch guards. With epsilon and momentum (where the node has them)
    /// supplied at execute, the plan computes exactly what the same plan computes with them baked
    /// in, and a different epsilon changes the result (the kernels read the supplied value).
    /// Then, without a launch, execute refuses every bound device pointer and the workspace when
    /// one is not 16-byte aligned, a negative or NaN epsilon and an infinite momentum; the plan
    /// still runs after; a refused execute writes neither the outputs nor the workspace.
    /// @p family pins the plan to a kernel family (empty: the default pick); a pinned family
    /// must plan with a workspace, so its alignment guard is reached, and a pinned two-launch
    /// plan shows that a refused scalar launches neither half.
    void runtimeScalarsAndLaunchGuards(BnCase testCase, const std::string& family = {})
    {
        testCase.epsilon = 0.25;
        testCase.momentum = 0.3;
        const auto baked = buildBatchnormGraph(testCase);
        std::vector<KnobSetting> knobs;
        if(!family.empty())
        {
            knobs.emplace_back(KERNEL_FAMILY_KNOB, familyOrdinal(family));
        }
        ASSERT_EQ(tryBuild(*baked.graph, knobs), "");
        testCase.runtimeScalars = true;
        const auto built = buildBatchnormGraph(testCase);
        ASSERT_EQ(tryBuild(*built.graph, knobs), "");
        hipdnn_test_sdk::utilities::GraphTensorBundle cpuBundle;
        hipdnn_test_sdk::utilities::GraphTensorBundle gpuBundle;
        std::vector<typename ServedEngineHarness<BnCase>::OutputTensor> outputs;
        this->generateBundles(*built.graph, cpuBundle, gpuBundle, outputs);
        _positive = built.positiveUids;
        initializeBundle(*built.graph, gpuBundle, 41);
        int64_t workspaceSize = 0;
        auto result = built.graph->get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        int64_t bakedWorkspaceSize = 0;
        result = baked.graph->get_workspace_size(bakedWorkspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        if(!family.empty())
        {
            ASSERT_GT(workspaceSize, 0)
                << testCase.name << ": the " << family << " plan uses no workspace";
        }
        // Room for an offset workspace pointer; nothing is launched through it.
        const hipdnn_data_sdk::utilities::Workspace workspace(
            static_cast<size_t>(std::max(workspaceSize, bakedWorkspaceSize)) + 256);
        auto* aligned = workspace.get();
        ASSERT_EQ(reinterpret_cast<uintptr_t>(aligned) % 16, 0U);
        auto pack = gpuBundle.toDeviceVariantPack();
        auto bakedPack = pack;
        bakedPack.erase(UID_EPSILON);
        bakedPack.erase(UID_MOMENTUM);
        // Host scalars, as the frontend requires of a runtime pass-by-value operand.
        float epsilon = 0.25F;
        float momentum = 0.3F;
        const bool hasEpsilon = pack.count(UID_EPSILON) != 0;
        const bool hasMomentum = pack.count(UID_MOMENTUM) != 0;
        if(hasEpsilon)
        {
            pack[UID_EPSILON] = &epsilon;
        }
        if(hasMomentum)
        {
            pack[UID_MOMENTUM] = &momentum;
        }
        const auto execute
            = [&](Graph& graph, std::unordered_map<int64_t, void*> buffers, void* ws) {
                  auto status = graph.execute(this->_handle, buffers, ws);
                  EXPECT_EQ(hipStreamSynchronize(this->stream()), hipSuccess);
                  return status;
              };
        // Every output's bytes, read back from the device.
        const auto outputBytes = [&]() {
            std::vector<std::vector<unsigned char>> bytes;
            for(const auto& output : outputs)
            {
                const auto& tensor = gpuBundle.tensors.at(output.uid);
                bytes.emplace_back(tensor->elementSpace() * tensor->elementSize());
                EXPECT_EQ(hipMemcpy(bytes.back().data(),
                                    pack.at(output.uid),
                                    bytes.back().size(),
                                    hipMemcpyDeviceToHost),
                          hipSuccess);
            }
            return bytes;
        };
        // A refused execute launches nothing: the outputs and the whole workspace allocation are
        // filled with a sentinel byte first and must still hold only that byte afterwards (a
        // zero-fill or an earlier step of a multi-launch plan would change them).
        const size_t workspaceBytes
            = static_cast<size_t>(std::max(workspaceSize, bakedWorkspaceSize)) + 256;
        const auto expectRefused = [&](const std::unordered_map<int64_t, void*>& buffers,
                                       void* ws,
                                       const std::string& what) {
            constexpr int SENTINEL = 0xA5;
            ASSERT_EQ(hipMemset(aligned, SENTINEL, workspaceBytes), hipSuccess);
            for(const auto& output : outputs)
            {
                const auto& tensor = gpuBundle.tensors.at(output.uid);
                ASSERT_EQ(hipMemset(pack.at(output.uid),
                                    SENTINEL,
                                    tensor->elementSpace() * tensor->elementSize()),
                          hipSuccess);
            }
            EXPECT_NE(execute(*built.graph, buffers, ws).code, ErrorCode::OK)
                << testCase.name << ": " << what;
            std::vector<unsigned char> wsBytes(workspaceBytes);
            ASSERT_EQ(hipMemcpy(wsBytes.data(), aligned, workspaceBytes, hipMemcpyDeviceToHost),
                      hipSuccess);
            const auto untouched = [](const std::vector<unsigned char>& bytes) {
                return std::all_of(bytes.begin(), bytes.end(), [](unsigned char byte) {
                    return byte == SENTINEL;
                });
            };
            EXPECT_TRUE(untouched(wsBytes))
                << testCase.name << ": " << what << ": the refused execute wrote the workspace";
            for(const auto& bytes : outputBytes())
            {
                EXPECT_TRUE(untouched(bytes))
                    << testCase.name << ": " << what << ": the refused execute wrote an output";
            }
        };

        result = execute(*baked.graph, bakedPack, aligned);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const auto bakedResult = outputBytes();
        result = execute(*built.graph, pack, aligned);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_TRUE(outputBytes() == bakedResult)
            << testCase.name << ": the runtime scalars computed another result than the baked ones";
        if(hasEpsilon)
        {
            epsilon = 1e-5F;
            ASSERT_EQ(execute(*built.graph, pack, aligned).code, ErrorCode::OK);
            EXPECT_FALSE(outputBytes() == bakedResult)
                << testCase.name << ": a different runtime epsilon changed nothing";
            epsilon = 0.25F;
        }

        for(const auto& [uid, pointer] : gpuBundle.toDeviceVariantPack())
        {
            if(uid == UID_EPSILON || uid == UID_MOMENTUM)
            {
                continue;
            }
            auto shifted = pack;
            shifted[uid] = static_cast<char*>(pointer) + 4;
            expectRefused(
                shifted, aligned, "tensor " + std::to_string(uid) + " 4 bytes past alignment");
        }
        if(workspaceSize > 0)
        {
            expectRefused(
                pack, static_cast<char*>(aligned) + 4, "workspace 4 bytes past alignment");
        }
        if(hasEpsilon)
        {
            for(const float bad : {-1e-5F, std::numeric_limits<float>::quiet_NaN()})
            {
                epsilon = bad;
                expectRefused(pack, aligned, "epsilon " + std::to_string(bad));
            }
            epsilon = 0.25F;
        }
        if(hasMomentum)
        {
            momentum = std::numeric_limits<float>::infinity();
            expectRefused(pack, aligned, "momentum " + std::to_string(momentum));
            momentum = 0.3F;
        }
        // The refusals changed nothing: the plan still runs and computes the same result.
        result = execute(*built.graph, pack, aligned);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_TRUE(outputBytes() == bakedResult)
            << testCase.name << ": the result changed after the refused executions";
    }

    /// Whether the engine offers @p graph at all (the other operations, the documented refusals).
    bool offered(const BuiltGraph& built)
    {
        return offersToServe(*built.graph);
    }

    /// The families that serve @p testCase, build only.
    std::set<std::string> familiesServing(const BnCase& testCase)
    {
        std::set<std::string> served;
        for(const auto& family : Traits::families())
        {
            const auto built = buildBatchnormGraph(testCase);
            if(tryBuild(*built.graph, {KnobSetting(KERNEL_FAMILY_KNOB, familyOrdinal(family))})
                   .empty())
            {
                served.insert(family);
            }
        }
        return served;
    }

    static int64_t engineId()
    {
        return hipdnn_data_sdk::utilities::engineNameToId(Traits::ENGINE_NAME);
    }

    std::set<int64_t> _positive;
};

/// One activation shape the suites run: N, C and the spatial extents (rank 3, 4 or 5), in either
/// layout. The odd channel counts, the tiny and the large reductions, the folds of rank 3 and 5
/// and the many-channel shape each reach a different family of the catalogs.
struct Shape
{
    std::vector<int64_t> dims;
    bool channelsLast;
};

inline const std::vector<Shape>& coreShapes()
{
    static const std::vector<Shape> s_shapes{
        {{2, 16, 8, 8}, false}, // small NCHW
        {{4, 64, 14, 14}, false}, // NCHW
        {{8, 3, 5, 5}, false}, // odd small C
        {{2, 16, 8, 8}, true}, // small NHWC
        {{4, 64, 14, 14}, true}, // NHWC
        {{3, 33, 5, 7}, true}, // odd C, NHWC
        {{2, 8, 4, 4, 4}, false}, // NCDHW
        {{2, 16, 3, 5, 5}, true}, // NDHWC
        {{4, 16, 32}, false}, // NCL: rank 3, folded into (1, L)
        {{4, 16, 32}, true}, // NLC
        {{1, 32, 7, 7}, false}, // N = 1
        {{32, 64, 28, 28}, false}, // large reduction, channel-first
        {{32, 128, 14, 14}, true}, // large reduction, channels-last
        {{2, 8, 1, 1}, false}, // two values per channel
        {{2, 512, 7, 7}, false}, // many channels
    };
    return s_shapes;
}

/// Tolerance multiplier of a shape: a mean over a couple of values cancels.
inline float shapeLooseness(const Shape& shape)
{
    int64_t values = shape.dims[0];
    for(size_t axis = 2; axis < shape.dims.size(); ++axis)
    {
        values *= shape.dims[axis];
    }
    return values <= 2 ? 8.0F : 1.0F;
}

inline const std::vector<DataType>& ioDtypes()
{
    static const std::vector<DataType> s_dtypes{
        DataType::HALF, DataType::BFLOAT16, DataType::FLOAT};
    return s_dtypes;
}

/// Shared case builders.
inline BnCase makeCase(const std::string& stem,
                       Form form,
                       std::vector<int64_t> dims,
                       bool channelsLast,
                       DataType io,
                       DataType out,
                       std::vector<std::string> mustServe = {},
                       int64_t residentCtas = 0,
                       float looseness = 1.0F)
{
    BnCase testCase;
    testCase.name = caseName(stem, dims, channelsLast, io, out)
                    + (residentCtas > 0 ? "_Ctas" + std::to_string(residentCtas) : "");
    testCase.form = form;
    testCase.io = io;
    testCase.out = out;
    testCase.channelsLast = channelsLast;
    testCase.dims = std::move(dims);
    testCase.residentCtas = residentCtas;
    testCase.mustServe = std::move(mustServe);
    testCase.looseness = looseness;
    return testCase;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration::batchnorm_aot_test
