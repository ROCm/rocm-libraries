// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>
#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <nlohmann/json.hpp>

#include "TestDescriptorRoot.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcRownormGraph.cpp
 * @brief The test-only engine test:rownorm (JitkcTestRownormPack.cpp) serving a hipDNN RMS-norm
 *        graph through the jitkc adapter, from graph match to launch.
 *
 * TestJitkcRownormGraph runs on the host: the graph matcher accepts the inference RMS-norm
 * graphs rownorm computes and declines the rest, and the engine's state manager over the
 * packed `jitkc_fixtures` catalog offers only kernels whose knob vector serves the graph
 * (dtype, and the descriptor's applicability through checkJitkcMatch), the shipped object
 * first. Building a plan loads code on the device, so it is not reachable here.
 *
 * TestJitkcRownormOnDevice needs a GPU: the engine built from the packed catalog plans and
 * executes the graph (loadJitkcKernel, applyJitkcLaunchDims, launchJitkc), the output is
 * checked against a host reference, and the JIT path (a `jitkc` UKD compiled at prepare) and
 * compileJitkcForSignature() run the same kernel.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;
using data_objects::NormFwdPhase;

constexpr std::string_view ENGINE = "test:rownorm";

/// The pack's symbols and tokens, spelled as literals so editing the pack cannot make these
/// pass.
constexpr PackSymbols ROWNORM{ENGINE,
                              "test.rownorm.graph_match",
                              "",
                              "test.rownorm.kernel_match",
                              "test.rownorm.score",
                              "test.rownorm.dispatch",
                              "test.rownorm.x.uid",
                              "test.rownorm.scale.uid",
                              "test.rownorm.y.uid"};
constexpr const char* ROWS_TOKEN = "test.rownorm.rows";
constexpr const char* COLUMNS_TOKEN = "test.rownorm.columns";
constexpr const char* EPSILON_TOKEN = "test.rownorm.epsilon.uid";

/// The single-node RMS-norm graph (FlydslRmsNormTestGraphs.hpp: x uid 1, gamma 2, epsilon 3,
/// y 4, every operand 16-byte aligned), in inference unless a case says otherwise.
flatbuffers::FlatBufferBuilder rmsNormGraph(DataType dataType, const std::vector<int64_t>& xDims)
{
    return buildFlydslRmsNormGraph(dataType, xDims);
}

std::optional<BoundTokens> bindings(flatbuffers::FlatBufferBuilder graph)
{
    const GraphFixture fixture(std::move(graph));
    return matchesGraph(ROWNORM, fixture.context());
}

// ---------------------------------------------------------------------------
// Host: graph matching
// ---------------------------------------------------------------------------

TEST(TestJitkcRownormGraph, MatchesAnInferenceRmsNormAndBindsRowsAndColumns)
{
    for(const DataType type : {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT})
    {
        SCOPED_TRACE(static_cast<int>(type));
        const auto bound = bindings(rmsNormGraph(type, {8, 4096}));
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(tryGetBoundInt(*bound, ROWS_TOKEN), std::optional<int64_t>(8));
        EXPECT_EQ(tryGetBoundInt(*bound, COLUMNS_TOKEN), std::optional<int64_t>(4096));
        EXPECT_EQ(tryGetBoundInt(*bound, ROWNORM.inputAToken),
                  std::optional<int64_t>(FLYDSL_X_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, ROWNORM.inputBToken),
                  std::optional<int64_t>(FLYDSL_SCALE_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, ROWNORM.outputToken),
                  std::optional<int64_t>(FLYDSL_Y_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, EPSILON_TOKEN),
                  std::optional<int64_t>(FLYDSL_EPSILON_UID));
    }
    // The explicit inference phase and an epsilon supplied at execute match too.
    EXPECT_TRUE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                 {8, 4096},
                                                 FLYDSL_TEST_EPSILON,
                                                 false,
                                                 std::nullopt,
                                                 std::nullopt,
                                                 std::nullopt,
                                                 false,
                                                 false,
                                                 NormFwdPhase::INFERENCE))
                    .has_value());
    EXPECT_TRUE(
        bindings(buildFlydslRmsNormGraph(DataType::HALF, {8, 4096}, 0.0F, true)).has_value());
}

TEST(TestJitkcRownormGraph, CollapsesTheLeadingAxesIntoRows)
{
    // cuDNN's layout: x {B*S, D, 1, 1}, gamma {1, D, 1, 1} normalises over D.
    const auto cudnn = bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                        {6, 512, 1, 1},
                                                        FLYDSL_TEST_EPSILON,
                                                        false,
                                                        std::vector<int64_t>{1, 512, 1, 1}));
    ASSERT_TRUE(cudnn.has_value());
    EXPECT_EQ(tryGetBoundInt(*cudnn, ROWS_TOKEN), std::optional<int64_t>(6));
    EXPECT_EQ(tryGetBoundInt(*cudnn, COLUMNS_TOKEN), std::optional<int64_t>(512));

    const auto rank3 = bindings(rmsNormGraph(DataType::FLOAT, {3, 5, 256}));
    ASSERT_TRUE(rank3.has_value());
    EXPECT_EQ(tryGetBoundInt(*rank3, ROWS_TOKEN), std::optional<int64_t>(15));
    EXPECT_EQ(tryGetBoundInt(*rank3, COLUMNS_TOKEN), std::optional<int64_t>(256));
}

TEST(TestJitkcRownormGraph, DeclinesWhatRownormDoesNotCompute)
{
    const std::vector<int64_t> dims{8, 4096};
    // A bias term.
    EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                  dims,
                                                  FLYDSL_TEST_EPSILON,
                                                  false,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  true))
                     .has_value());
    // Training, with and without the saved statistic: rownorm writes no inv_rms.
    EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                  dims,
                                                  FLYDSL_TEST_EPSILON,
                                                  false,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  false,
                                                  true,
                                                  NormFwdPhase::TRAINING))
                     .has_value());
    EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                  dims,
                                                  FLYDSL_TEST_EPSILON,
                                                  false,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  false,
                                                  false,
                                                  NormFwdPhase::TRAINING))
                     .has_value());
    // gamma in another dtype than x: rownorm reads all three in its one dtype.
    EXPECT_FALSE(
        bindings(
            buildFlydslRmsNormGraph(
                DataType::HALF, dims, FLYDSL_TEST_EPSILON, false, std::nullopt, DataType::FLOAT))
            .has_value());
    // A dtype rownorm has no knob value for.
    EXPECT_FALSE(bindings(rmsNormGraph(DataType::DOUBLE, dims)).has_value());
    // x not packed row-major (a padded row).
    EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                  dims,
                                                  FLYDSL_TEST_EPSILON,
                                                  false,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::vector<int64_t>{4160, 1}))
                     .has_value());
    // gamma broadcast over the row: not a normalised-axes vector.
    EXPECT_FALSE(
        bindings(buildFlydslRmsNormGraph(
                     DataType::HALF, dims, FLYDSL_TEST_EPSILON, false, std::vector<int64_t>{1}))
            .has_value());
    // An operand below the descriptor's 16-byte alignment.
    RmsNormGraphExtras underAligned;
    underAligned.alignment[FLYDSL_X_UID] = 8;
    EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                  dims,
                                                  FLYDSL_TEST_EPSILON,
                                                  false,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  std::nullopt,
                                                  false,
                                                  false,
                                                  NormFwdPhase::NOT_SET,
                                                  underAligned))
                     .has_value());
    // A baked epsilon no f32 computes a norm with.
    EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF, dims, -1.0F)).has_value());
    // Two nodes, and an override-shape graph.
    RmsNormGraphExtras twoNodes;
    twoNodes.secondNode = true;
    RmsNormGraphExtras overrideShape;
    overrideShape.overrideShapeEnabled = true;
    for(const auto& extras : {twoNodes, overrideShape})
    {
        EXPECT_FALSE(bindings(buildFlydslRmsNormGraph(DataType::HALF,
                                                      dims,
                                                      FLYDSL_TEST_EPSILON,
                                                      false,
                                                      std::nullopt,
                                                      std::nullopt,
                                                      std::nullopt,
                                                      false,
                                                      false,
                                                      NormFwdPhase::NOT_SET,
                                                      extras))
                         .has_value());
    }
    // More elements than rownorm's i32 indexing addresses.
    EXPECT_FALSE(bindings(rmsNormGraph(DataType::HALF, {65536, 32768})).has_value());
}

// ---------------------------------------------------------------------------
// The packed catalog (host and device)
// ---------------------------------------------------------------------------

#if defined(HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR) && defined(HKP_JITKC_AOT_ARCHS_ROWNORM)

/// The arches the rownorm fixture catalog compiled for.
std::vector<std::string> fixtureArchs()
{
    const std::string archs = HKP_JITKC_AOT_ARCHS_ROWNORM;
    std::vector<std::string> out;
    size_t start = 0;
    while(start < archs.size())
    {
        const size_t comma = std::min(archs.find(',', start), archs.size());
        if(comma > start)
        {
            out.push_back(archs.substr(start, comma - start));
        }
        start = comma + 1;
    }
    return out;
}

/// The test:rownorm set packed for @p arch, validated as a provider validates its own, or
/// nullopt when the fixture root holds none for it.
std::optional<ValidatedSet<Handle>> loadRownormSet(const std::string& arch)
{
    registerNativeIngestorSymbols();
    const auto shard
        = hip_kernel_provider::testing::descriptorSetRoot(HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR)
          / arch;
    if(!std::filesystem::is_directory(shard))
    {
        return std::nullopt;
    }
    auto sets = loadValidatedDescriptorSets<Handle>(shard);
    for(auto& validated : sets)
    {
        if(validated.set.engine.name == ENGINE)
        {
            return std::move(validated);
        }
    }
    return std::nullopt;
}

DeviceProperties deviceFor(const std::string& arch)
{
    DeviceProperties properties;
    properties.gcnArchName = arch;
    properties.warpSize = arch.rfind("gfx1", 0) == 0 && arch.size() >= 6 ? 32 : 64;
    return properties;
}

/// The dtype knob a UKD is compiled from (the artifact's knobs, else its metadata).
std::string dtypeOf(const KernelDefinition& kernel)
{
    const auto artifact = kernel.getStringMetadata("jitkc_artifact");
    if(!artifact.empty())
    {
        return nlohmann::json::parse(artifact).at("knobs").at("dtype").get<std::string>();
    }
    return kernel.getStringMetadata("dtype");
}

bool isShipped(const KernelDefinition& kernel)
{
    return kernel.source.kind == KernelSourceKind::KPACK;
}

TEST(TestJitkcRownormGraph, ThePackedCatalogOffersKernelsOfTheGraphsDtypeShippedFirst)
{
    const auto archs = fixtureArchs();
    if(archs.empty())
    {
        GTEST_SKIP() << "the rownorm fixture catalog compiled for no arch in this build";
    }
    const std::string& arch = archs.front();
    auto validated = loadRownormSet(arch);
    ASSERT_TRUE(validated.has_value()) << "no packed test:rownorm set for " << arch;
    const auto& manager = *validated->stateManager;

    const std::vector<std::pair<DataType, std::string>> types{
        {DataType::HALF, "f16"}, {DataType::BFLOAT16, "bf16"}, {DataType::FLOAT, "f32"}};
    for(const auto& [type, dtype] : types)
    {
        SCOPED_TRACE(dtype);
        const GraphFixture fixture(rmsNormGraph(type, {8, 4096}), deviceFor(arch));
        ASSERT_TRUE(manager.isApplicable(fixture.context()));
        const auto sorted = manager.sortedDefinitions(fixture.context());
        ASSERT_FALSE(sorted.empty());
        // The object shipped for this arch leads: a plan runs it with no compile.
        EXPECT_TRUE(isShipped(*sorted.front())) << sorted.front()->name;
        for(const auto* kernel : sorted)
        {
            EXPECT_EQ(dtypeOf(*kernel), dtype) << kernel->name;
        }
    }

    // cols = 4098 is not a multiple of the shipped vector width (vec 4): the descriptor's
    // applicability, which the kernel matcher evaluates through checkJitkcMatch, drops it.
    const GraphFixture odd(rmsNormGraph(DataType::HALF, {8, 4098}), deviceFor(arch));
    for(const auto* kernel : manager.sortedDefinitions(odd.context()))
    {
        EXPECT_FALSE(isShipped(*kernel)) << kernel->name;
    }

    // A graph the matcher declines leaves the engine inapplicable.
    const GraphFixture training(buildFlydslRmsNormGraph(DataType::HALF,
                                                        {8, 4096},
                                                        FLYDSL_TEST_EPSILON,
                                                        false,
                                                        std::nullopt,
                                                        std::nullopt,
                                                        std::nullopt,
                                                        false,
                                                        true,
                                                        NormFwdPhase::TRAINING),
                                deviceFor(arch));
    EXPECT_FALSE(manager.isApplicable(training.context()));
}

// ---------------------------------------------------------------------------
// Device: plan and execute
// ---------------------------------------------------------------------------

/// Checks that jitkc's compile worker can start. Fails loudly when JIT is unavailable unless
/// JITKC_TEST_ALLOW_NO_JIT=1 is set (as TestJitkcPrebuilt.cpp does).
void requireJit()
{
    const std::string unavailable = jitkcWorkerUnavailableReason();
    if(unavailable.empty())
    {
        return;
    }
    if(hipdnn_data_sdk::utilities::getEnv("JITKC_TEST_ALLOW_NO_JIT") == "1")
    {
        GTEST_SKIP() << "JIT unavailable (JITKC_TEST_ALLOW_NO_JIT=1): " << unavailable;
    }
    FAIL() << "JIT unavailable (set JITKC_TEST_ALLOW_NO_JIT=1 to skip): " << unavailable;
}

/// x, gamma and y on the device for a rows x cols problem in element type T. y starts as
/// NaN, so an element the kernel does not write fails the comparison.
template <typename T>
class Operands
{
public:
    Operands(int64_t rows, int64_t columns)
        : _rows(rows)
        , _columns(columns)
        , _x(static_cast<size_t>(rows * columns), T(0.0F))
        , _gamma(static_cast<size_t>(columns), T(0.0F))
    {
        for(int64_t row = 0; row < rows; ++row)
        {
            for(int64_t column = 0; column < columns; ++column)
            {
                // Eighths times a power of two: exact in bf16.
                _x[static_cast<size_t>(row * columns + column)]
                    = T(std::ldexp(0.5F + static_cast<float>((row + column) % 8) * 0.125F,
                                   static_cast<int>(row % 4) - 1));
            }
        }
        for(int64_t column = 0; column < columns; ++column)
        {
            _gamma[static_cast<size_t>(column)] = T(0.5F + static_cast<float>(column % 4) * 0.25F);
        }
        EXPECT_EQ(hipSuccess, hipMalloc(&_xDevice, bytes(_x.size())));
        EXPECT_EQ(hipSuccess, hipMalloc(&_gammaDevice, bytes(_gamma.size())));
        EXPECT_EQ(hipSuccess, hipMalloc(&_yDevice, bytes(_x.size())));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_xDevice, _x.data(), bytes(_x.size()), hipMemcpyHostToDevice));
        EXPECT_EQ(
            hipSuccess,
            hipMemcpy(_gammaDevice, _gamma.data(), bytes(_gamma.size()), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess, hipMemset(_yDevice, 0xFF, bytes(_x.size())));
    }

    ~Operands()
    {
        static_cast<void>(hipFree(_xDevice));
        static_cast<void>(hipFree(_gammaDevice));
        static_cast<void>(hipFree(_yDevice));
    }

    Operands(const Operands&) = delete;
    Operands& operator=(const Operands&) = delete;

    std::vector<hipdnnPluginDeviceBuffer_t> buffers() const
    {
        return {hipdnnPluginDeviceBuffer_t{FLYDSL_X_UID, _xDevice},
                hipdnnPluginDeviceBuffer_t{FLYDSL_SCALE_UID, _gammaDevice},
                hipdnnPluginDeviceBuffer_t{FLYDSL_Y_UID, _yDevice}};
    }

    /// The largest relative error of y against the host reference (in double from the
    /// quantised inputs), with an absolute floor of 1e-3; also the element it occurred at.
    std::pair<double, size_t> worstError(double epsilon) const
    {
        std::vector<T> y(_x.size(), T(0.0F));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(y.data(), _yDevice, bytes(y.size()), hipMemcpyDeviceToHost));
        double worst = 0.0;
        size_t at = 0;
        for(int64_t row = 0; row < _rows; ++row)
        {
            double sumOfSquares = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                const auto v = static_cast<double>(
                    static_cast<float>(_x[static_cast<size_t>(row * _columns + column)]));
                sumOfSquares += v * v;
            }
            const double scale
                = 1.0 / std::sqrt(sumOfSquares / static_cast<double>(_columns) + epsilon);
            for(int64_t column = 0; column < _columns; ++column)
            {
                const auto index = static_cast<size_t>(row * _columns + column);
                const double expected = static_cast<double>(static_cast<float>(_x[index])) * scale
                                        * static_cast<double>(static_cast<float>(
                                            _gamma[static_cast<size_t>(column)]));
                const double actual = static_cast<double>(static_cast<float>(y[index]));
                const double error
                    = std::isfinite(actual)
                          ? std::abs(actual - expected) / std::max(std::abs(expected), 1e-3)
                          : std::numeric_limits<double>::infinity();
                if(!(error <= worst))
                {
                    worst = error;
                    at = index;
                }
            }
        }
        return {worst, at};
    }

private:
    static size_t bytes(size_t elements)
    {
        return elements * sizeof(T);
    }

    int64_t _rows;
    int64_t _columns;
    std::vector<T> _x;
    std::vector<T> _gamma;
    void* _xDevice = nullptr;
    void* _gammaDevice = nullptr;
    void* _yDevice = nullptr;
};

class TestJitkcRownormOnDevice : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
        _device.gcnArchName = properties.gcnArchName;
        _device.warpSize = properties.warpSize;
        _device.multiProcessorCount = properties.multiProcessorCount;
        _arch = std::string(hipdnn_plugin_sdk::stripArchFeatures(_device.gcnArchName));
        _validated = loadRownormSet(_arch);
        if(!_validated.has_value())
        {
            const auto archs = fixtureArchs();
            // An arch the catalog compiled for must have its packed set: its absence is a
            // packing regression, not an arch this build does not target.
            if(std::find(archs.begin(), archs.end(), _arch) != archs.end())
            {
                GTEST_FAIL() << "the rownorm fixture catalog compiled for " << _arch
                             << ", but no packed test:rownorm set loads for it";
            }
            GTEST_SKIP() << "this build packed no test:rownorm catalog for " << _arch;
        }
    }

    /// Builds the engine over the packed set, plans @p graph and executes it on @p operands
    /// with @p epsilon supplied at execute when @p runtimeEpsilon; returns the plan's kernel.
    template <typename T>
    KernelDefinition planAndExecute(const flatbuffers::FlatBufferBuilder& builder,
                                    const Operands<T>& operands,
                                    std::optional<float> runtimeEpsilon = std::nullopt)
    {
        auto validated = loadRownormSet(_arch);
        EXPECT_TRUE(validated.has_value());
        const auto engine = makeEngine<Handle, Settings, Context>(
            validated->set, std::move(validated->stateManager), deviceResolver());
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        Handle handle;
        EXPECT_TRUE(engine->isApplicable(handle, graph));

        const hipdnn_test_sdk::utilities::MockEngineConfig engineConfig;
        EXPECT_CALL(engineConfig, isValid()).WillRepeatedly(::testing::Return(false));
        EXPECT_CALL(engineConfig, engineId())
            .WillRepeatedly(::testing::Return(hipdnn_data_sdk::utilities::engineNameToId(ENGINE)));
        Context context;
        EXPECT_NO_THROW(engine->initializeExecutionContext(handle, graph, engineConfig, context));
        if(!context.hasValidPlan())
        {
            ADD_FAILURE() << "test:rownorm built no plan";
            return {};
        }
        auto buffers = operands.buffers();
        float epsilon = runtimeEpsilon.value_or(0.0F);
        if(runtimeEpsilon.has_value())
        {
            // A pass-by-value scalar is read from host memory.
            buffers.push_back(hipdnnPluginDeviceBuffer_t{FLYDSL_EPSILON_UID, &epsilon});
        }
        EXPECT_NO_THROW(context.plan().execute(
            handle, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr));
        EXPECT_EQ(hipSuccess, hipStreamSynchronize(handle.getStream()));
        return dynamic_cast<const GenericPlan<Handle>&>(context.plan()).kernel();
    }

    /// A `jitkc` UKD of the packed set offered for @p context, or nullopt.
    std::optional<KernelDefinition> jitKernel(const MatchContext& context) const
    {
        for(const auto* kernel : _validated->stateManager->sortedDefinitions(context))
        {
            if(kernel->source.kind == KernelSourceKind::JITKC)
            {
                return *kernel;
            }
        }
        return std::nullopt;
    }

    DeviceProperties _device;
    std::string _arch;
    std::optional<ValidatedSet<Handle>> _validated;
};

template <typename T>
void expectWithin(const Operands<T>& operands, float epsilon, double tolerance)
{
    const auto [worst, at] = operands.worstError(static_cast<double>(epsilon));
    EXPECT_LE(worst, tolerance) << "worst relative error at element " << at;
}

TEST_F(TestJitkcRownormOnDevice, TheEnginePlansAndExecutesTheGraphOnTheShippedObject)
{
    {
        SCOPED_TRACE("f16");
        const Operands<hipdnn_data_sdk::types::half> operands(8, 4096);
        const auto kernel
            = planAndExecute(buildFlydslRmsNormGraph(DataType::HALF, {8, 4096}), operands);
        EXPECT_EQ(kernel.source.kind, KernelSourceKind::KPACK) << kernel.name;
        expectWithin(operands, FLYDSL_TEST_EPSILON, 2e-3);
    }
    {
        SCOPED_TRACE("bf16, rank 3");
        const Operands<hipdnn_data_sdk::types::bfloat16> operands(15, 256);
        planAndExecute(buildFlydslRmsNormGraph(DataType::BFLOAT16, {3, 5, 256}), operands);
        expectWithin(operands, FLYDSL_TEST_EPSILON, 1e-2);
    }
    {
        SCOPED_TRACE("f32, epsilon supplied at execute");
        const Operands<float> operands(4, 1024);
        planAndExecute(
            buildFlydslRmsNormGraph(DataType::FLOAT, {4, 1024}, 0.0F, true), operands, 1e-3F);
        expectWithin(operands, 1e-3F, 1e-4);
    }
}

TEST_F(TestJitkcRownormOnDevice, AJitKernelCompilesAtPrepareAndComputesTheGraph)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    if(IsSkipped())
    {
        return;
    }
    const GraphFixture fixture(buildFlydslRmsNormGraph(DataType::HALF, {8, 4096}), _device);
    const auto bound = matchesGraph(ROWNORM, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = jitKernel(fixture.context());
    ASSERT_TRUE(kernel.has_value()) << "the packed catalog offers no JIT kernel for the graph";

    const auto& handler = dispatchHandler(ROWNORM);
    const auto prepared = handler.prepare(fixture.context(), *bound, *kernel);
    ASSERT_NE(prepared, nullptr);
    const Operands<hipdnn_data_sdk::types::half> operands(8, 4096);
    const auto buffers = operands.buffers();
    const Handle handle;
    handler.launch(
        handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(handle.getStream()));
    expectWithin(operands, FLYDSL_TEST_EPSILON, 2e-3);
}

TEST_F(TestJitkcRownormOnDevice, CompileForSignatureServesTheJitKernelOnly)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    if(IsSkipped())
    {
        return;
    }
    const GraphFixture fixture(buildFlydslRmsNormGraph(DataType::HALF, {8, 4096}), _device);
    // rownorm's arguments: x, gamma, y (pointers), rows, cols (i32), eps (f32).
    const std::vector<KernelArgument> signature{{"global_buffer", 8, 0, "x"},
                                                {"global_buffer", 8, 0, "gamma"},
                                                {"global_buffer", 8, 0, "y"},
                                                {"by_value", 4, 0, "rows"},
                                                {"by_value", 4, 0, "cols"},
                                                {"by_value", 4, 0, "eps"}};
    const auto kernel = jitKernel(fixture.context());
    ASSERT_TRUE(kernel.has_value());
    EXPECT_TRUE(compileJitkcForSignature(fixture.context(), *kernel, signature).has_value());

    // Another layout is refused, and a shipped object is not this function's to load.
    auto shorter = signature;
    shorter.pop_back();
    EXPECT_THROW(compileJitkcForSignature(fixture.context(), *kernel, shorter),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    for(const auto* candidate : _validated->stateManager->sortedDefinitions(fixture.context()))
    {
        if(isShipped(*candidate))
        {
            EXPECT_FALSE(
                compileJitkcForSignature(fixture.context(), *candidate, signature).has_value());
            break;
        }
    }
}

#endif // HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR && HKP_JITKC_AOT_ARCHS_ROWNORM

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
