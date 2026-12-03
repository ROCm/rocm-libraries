// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormDeviceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormTestGraphs.hpp"

/**
 * @file TestRockeLayernormFwdInferenceEngine.cpp
 * @brief hipkernel:RockeLayernormFwdInference across all four native seams
 *        (graph_match, kernel_match, score, dispatch), plus a real launch against this
 *        engine's own catalog kernel when one is staged for the current device.
 *
 * The census over what the pack SHIPS (pack/kernel counts, knobs, SDK version) lives next
 * door in TestRockeLayernormFwdInferencePacks.cpp, mirroring the Gfx950ConvFwdAot split.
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

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

bool matches(const MatchContext& context)
{
    return matchesGraph(ROCKE_LAYERNORM_FWD_INFERENCE, context).has_value();
}

BoundTokens bindingsFor(const MatchContext& context)
{
    auto bound = matchesGraph(ROCKE_LAYERNORM_FWD_INFERENCE, context);
    if(!bound.has_value())
    {
        throw std::logic_error("test graph does not match the pack it is dispatched against");
    }
    return std::move(*bound);
}

/// A kernel carrying exactly the metadata quintuple this pack's KMD declares
/// (rocke_layernorm_fwd_inference.kmd.json): dtype, block_threads, vec, fast_reduce,
/// cheap_reduce.
KernelDefinition rockeLayernormKernel(const std::string& dtype,
                                      int64_t blockThreads = 256,
                                      int64_t vec = 4,
                                      int64_t fastReduce = 0,
                                      int64_t cheapReduce = 0,
                                      int64_t priority = 50)
{
    KernelDefinition kernel;
    kernel.name = "rocke_layernorm2d_fwd_" + dtype + "_b" + std::to_string(blockThreads);
    kernel.priority = priority;
    kernel.metadata = {{std::string(ROCKE_LN_DTYPE_FIELD), dtype},
                       {std::string(ROCKE_LN_BLOCK_THREADS_FIELD), blockThreads},
                       {std::string(ROCKE_LN_VEC_FIELD), vec},
                       {std::string(ROCKE_LN_FAST_REDUCE_FIELD), fastReduce},
                       {std::string(ROCKE_LN_CHEAP_REDUCE_FIELD), cheapReduce}};
    return kernel;
}

// ---------------------------------------------------------------------------
// graph_match: what this pack accepts
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdInferenceGraphMatch, AcceptsDefaultBf16Graph)
{
    const GraphFixture fixture(buildRockeLayernormGraph());
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, AcceptsF16Graph)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::HALF));
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, AcceptsExplicitInferencePhase)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16,
                                                        {8, 4096},
                                                        1,
                                                        NormFwdPhase::INFERENCE));
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, AcceptsNotSetPhase)
{
    const GraphFixture fixture(
        buildRockeLayernormGraph(DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET));
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsTrainingPhase)
{
    const GraphFixture fixture(
        buildRockeLayernormGraph(DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::TRAINING));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsMeanPresentEvenInInferencePhase)
{
    LayernormGraphExtras extras;
    extras.withMean = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::INFERENCE, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsInvVariancePresentEvenInNotSetPhase)
{
    LayernormGraphExtras extras;
    extras.withInvVariance = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsBothStatisticsPresent)
{
    LayernormGraphExtras extras;
    extras.withMean = true;
    extras.withInvVariance = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::TRAINING, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsUnsupportedFp32Dtype)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::FLOAT));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsGammaDtypeMismatchedWithX)
{
    LayernormGraphExtras extras;
    extras.scaleDataType = DataType::FLOAT;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsBetaDtypeMismatchedWithX)
{
    LayernormGraphExtras extras;
    extras.biasDataType = DataType::HALF;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsGammaShapeMismatchedWithNormalizedAxes)
{
    LayernormGraphExtras extras;
    extras.scaleDims = std::vector<int64_t>{2048}; // x's normalized axis is 4096 wide.
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsBetaShapeMismatchedWithNormalizedAxes)
{
    LayernormGraphExtras extras;
    extras.biasDims = std::vector<int64_t>{2048};
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsNonPackedXLayout)
{
    LayernormGraphExtras extras;
    // A row stride wider than the column count: x is a view into a larger buffer, not
    // packed -- the dynamic kernel has no stride argument to serve this.
    extras.xStrides = std::vector<int64_t>{8192, 1};
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsNonPackedYLayout)
{
    LayernormGraphExtras extras;
    extras.yStrides = std::vector<int64_t>{8192, 1};
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsVirtualXOperand)
{
    LayernormGraphExtras extras;
    extras.virtualX = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsOperandsWithoutDeclaredVectorAlignment)
{
    LayernormGraphExtras extras;
    extras.alignment = 2; // Below the 16-byte vector alignment every operand must declare.
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsNonFiniteBakedEpsilon)
{
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET,
        std::numeric_limits<float>::quiet_NaN()));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsNegativeBakedEpsilon)
{
    const GraphFixture fixture(
        buildRockeLayernormGraph(DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, -1e-5F));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, AcceptsRuntimeSuppliedEpsilon)
{
    LayernormGraphExtras extras;
    extras.runtimeEpsilon = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsGraphsWithMoreThanOneNode)
{
    LayernormGraphExtras extras;
    extras.secondNode = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, RejectsOverrideShapeEnabledGraphs)
{
    LayernormGraphExtras extras;
    extras.overrideShapeEnabled = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, AcceptsMultiAxisNormalizationOverARank3Input)
{
    // x: [batch, D0, D1]; the last two axes are normalized together, gamma/beta take their
    // shape -- the multi-axis form explicitNormalizedSplit's offset arithmetic exists for.
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16, {4, 16, 32}, 2));
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdInferenceGraphMatch, BindsRowsAndColumnsFromTheNormalizedSplit)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16, {8, 4096}));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_ROWS_TOKEN), 8);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_COLUMNS_TOKEN), 4096);
}

// ---------------------------------------------------------------------------
// kernel_match: which catalog kernels serve a matched graph
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdInferenceKernelMatch, MatchesAKernelOfTheSameDtype)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_FWD_INFERENCE, fixture.context(), rockeLayernormKernel("bf16"), bound));
}

TEST(TestRockeLayernormFwdInferenceKernelMatch, RejectsAKernelOfADifferentDtype)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_FALSE(matchesKernel(
        ROCKE_LAYERNORM_FWD_INFERENCE, fixture.context(), rockeLayernormKernel("f16"), bound));
}

TEST(TestRockeLayernormFwdInferenceKernelMatch, IsIndifferentToBlockSizeVecAndReductionKnobs)
{
    // Every knob combination for a dtype is an equally valid serving kernel -- score, not
    // kernel_match, is what ranks them (plan §2.2: "kernel_match: dtype I/O, smv == 0").
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::HALF));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_FWD_INFERENCE,
                              fixture.context(),
                              rockeLayernormKernel("f16", 1024, 8, 1, 1),
                              bound));
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_FWD_INFERENCE,
                              fixture.context(),
                              rockeLayernormKernel("f16", 64, 2, 0, 0),
                              bound));
}

// ---------------------------------------------------------------------------
// score: how survivors are ranked
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdInferenceScore, ReflectsTheKernelsOwnPriorityField)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    const auto higher = rockeLayernormKernel("bf16", 256, 4, 0, 0, /*priority=*/90);
    const auto lower = rockeLayernormKernel("bf16", 64, 2, 0, 0, /*priority=*/10);
    EXPECT_GT(scoreKernel(ROCKE_LAYERNORM_FWD_INFERENCE, fixture.context(), higher, bound),
             scoreKernel(ROCKE_LAYERNORM_FWD_INFERENCE, fixture.context(), lower, bound));
}

TEST(TestRockeLayernormFwdInferenceScore, IsDeterministicForTheSameKernel)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    const auto kernel = rockeLayernormKernel("bf16");
    EXPECT_EQ(scoreKernel(ROCKE_LAYERNORM_FWD_INFERENCE, fixture.context(), kernel, bound),
             scoreKernel(ROCKE_LAYERNORM_FWD_INFERENCE, fixture.context(), kernel, bound));
}

// ---------------------------------------------------------------------------
// dispatch: workspace and the matcher-vs-dispatch contract, without a device
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdInferenceDispatch, NeedsNoWorkspace)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16));
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_INFERENCE);
    const auto bound = bindingsFor(fixture.context());

    // The dynamic kernel reduces entirely in registers and LDS, one block per row: no
    // workspace at any knob combination. Answered from metadata alone, no loader involved.
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), bound, rockeLayernormKernel("bf16")), 0U);
    EXPECT_EQ(
        handler.workspaceBytes(fixture.context(), bound, rockeLayernormKernel("bf16", 1024, 8, 1, 1)),
        0U);
}

TEST(TestRockeLayernormFwdInferenceDispatch, RefusesToPrepareWithoutTheMatchersBindings)
{
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16));
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_INFERENCE);

    // Binding lookup throws on a missing token before anything opens an archive or touches
    // the graph's node a second time.
    EXPECT_THROW(
        handler.prepare(fixture.context(), BoundTokens{}, rockeLayernormKernel("bf16")),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

// ---------------------------------------------------------------------------
// dispatch on device: a real launch out of the staged catalog
// ---------------------------------------------------------------------------

/// Host and device X, Gamma, Beta and Y for one LayerNorm forward, freed on scope exit.
///
/// Values are eighths times a power of two, exact in bf16's 8 mantissa bits, so the only
/// error the comparison can see is the kernel's reduction and rsqrt, not quantization of
/// the inputs this harness picked.
template <typename T, typename G = T>
class LayernormBuffers
{
public:
    LayernormBuffers(int64_t rows, int64_t columns)
        : _rows(rows)
        , _columns(columns)
        , _x(static_cast<size_t>(rows * columns))
        , _gamma(static_cast<size_t>(columns))
        , _beta(static_cast<size_t>(columns))
    {
        for(int64_t row = 0; row < rows; ++row)
        {
            for(int64_t column = 0; column < columns; ++column)
            {
                const float value
                    = std::ldexp(0.5F + static_cast<float>((row + column) % 8) * 0.125F,
                                static_cast<int>(row % 4) - 1);
                _x[static_cast<size_t>(row * columns + column)] = T(value);
            }
        }
        for(int64_t column = 0; column < columns; ++column)
        {
            _gamma[static_cast<size_t>(column)] = G(0.5F + static_cast<float>(column % 4) * 0.25F);
            _beta[static_cast<size_t>(column)] = G(static_cast<float>(column % 3) * 0.0625F);
        }

        EXPECT_EQ(hipSuccess, hipMalloc(&_xDevice, _x.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_gammaDevice, _gamma.size() * sizeof(G)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_betaDevice, _beta.size() * sizeof(G)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_yDevice, _x.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess,
                 hipMemcpy(_xDevice, _x.data(), _x.size() * sizeof(T), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess,
                 hipMemcpy(
                     _gammaDevice, _gamma.data(), _gamma.size() * sizeof(G), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess,
                 hipMemcpy(
                     _betaDevice, _beta.data(), _beta.size() * sizeof(G), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess, hipMemset(_yDevice, 0xFF, _x.size() * sizeof(T)));
    }

    ~LayernormBuffers()
    {
        static_cast<void>(hipFree(_xDevice));
        static_cast<void>(hipFree(_gammaDevice));
        static_cast<void>(hipFree(_betaDevice));
        static_cast<void>(hipFree(_yDevice));
    }

    LayernormBuffers(const LayernormBuffers&) = delete;
    LayernormBuffers& operator=(const LayernormBuffers&) = delete;

    std::vector<hipdnnPluginDeviceBuffer_t> descriptors() const
    {
        return {hipdnnPluginDeviceBuffer_t{ROCKE_LN_X_UID, _xDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_SCALE_UID, _gammaDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BIAS_UID, _betaDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_Y_UID, _yDevice}};
    }

    std::vector<T> readOutput() const
    {
        std::vector<T> result(_x.size());
        EXPECT_EQ(
            hipSuccess,
            hipMemcpy(result.data(), _yDevice, result.size() * sizeof(T), hipMemcpyDeviceToHost));
        return result;
    }

    /// y = (x - mean) / sqrt(var + eps) * gamma + beta per row, fp64 throughout, from the
    /// quantised inputs actually launched -- this is the fp64 reference the plan's §4 and
    /// the rocke parity harness (norm_bench_common.VALIDATE_TOL) both compare against.
    std::vector<double> reference(double epsilon) const
    {
        std::vector<double> expected(_x.size());
        for(int64_t row = 0; row < _rows; ++row)
        {
            double sum = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                sum += static_cast<double>(
                    static_cast<float>(_x[static_cast<size_t>(row * _columns + column)]));
            }
            const double mean = sum / static_cast<double>(_columns);
            double variance = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                const double centered = static_cast<double>(static_cast<float>(
                                            _x[static_cast<size_t>(row * _columns + column)]))
                                       - mean;
                variance += centered * centered;
            }
            variance /= static_cast<double>(_columns);
            const double invStd = 1.0 / std::sqrt(variance + epsilon);
            for(int64_t column = 0; column < _columns; ++column)
            {
                const double centered = static_cast<double>(static_cast<float>(
                                            _x[static_cast<size_t>(row * _columns + column)]))
                                       - mean;
                const double gamma = static_cast<double>(static_cast<float>(_gamma[static_cast<size_t>(column)]));
                const double beta = static_cast<double>(static_cast<float>(_beta[static_cast<size_t>(column)]));
                expected[static_cast<size_t>(row * _columns + column)] = centered * invStd * gamma + beta;
            }
        }
        return expected;
    }

private:
    int64_t _rows;
    int64_t _columns;
    std::vector<T> _x;
    std::vector<G> _gamma;
    std::vector<G> _beta;
    T* _xDevice = nullptr;
    G* _gammaDevice = nullptr;
    G* _betaDevice = nullptr;
    T* _yDevice = nullptr;
};

/// VALIDATE_TOL from rocke/library/benchmarks/common/norm_bench_common.py: the same
/// absolute-error gate the rocke parity/validate harness uses for this kernel family,
/// reused here rather than invented so a pass here means what a pass there means.
double rockeLayernormAbsoluteTolerance(const std::string& dtype)
{
    return dtype == "f16" ? 5e-3 : 4e-2;
}

template <typename T>
void expectRockeLayernormMatchesReference(const std::string& dtype,
                                          int64_t blockThreads,
                                          int64_t vec,
                                          int64_t rows,
                                          int64_t columns,
                                          float epsilon = ROCKE_LN_TEST_EPSILON)
{
    KernelDefinition kernel;
    if(!findStagedRockeLayernormKernel(dtype, blockThreads, vec, 0, 0, kernel))
    {
        reportRockeLayernormUnstaged("nothing staged for dtype=" + dtype
                                     + " block_threads=" + std::to_string(blockThreads)
                                     + " vec=" + std::to_string(vec)
                                     + " fast_reduce=0 cheap_reduce=0");
        return;
    }

    const auto dataType = dtype == "f16" ? DataType::HALF : DataType::BFLOAT16;
    const GraphFixture fixture(
        buildRockeLayernormGraph(
            dataType, {rows, columns}, 1, NormFwdPhase::NOT_SET, epsilon),
        rockeLayernormDeviceProperties());
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_INFERENCE);

    const auto prepared = handler.prepare(fixture.context(), bindingsFor(fixture.context()), kernel);
    ASSERT_NE(prepared, nullptr);

    const LayernormBuffers<T> buffers(rows, columns);
    const auto descriptors = buffers.descriptors();
    const Handle handle;

    handler.launch(
        handle, *prepared, descriptors.data(), static_cast<uint32_t>(descriptors.size()), nullptr);
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

    const auto actual = buffers.readOutput();
    const auto expected = buffers.reference(static_cast<double>(epsilon));
    ASSERT_EQ(actual.size(), expected.size());

    double worstAbs = 0.0;
    size_t worstIndex = 0;
    for(size_t i = 0; i < actual.size(); ++i)
    {
        const auto got = static_cast<double>(static_cast<float>(actual[i]));
        const double error = std::isfinite(got) ? std::abs(got - expected[i])
                                                 : std::numeric_limits<double>::infinity();
        if(error > worstAbs)
        {
            worstAbs = error;
            worstIndex = i;
        }
    }
    EXPECT_LE(worstAbs, rockeLayernormAbsoluteTolerance(dtype))
        << "at element " << worstIndex << ": got "
        << static_cast<float>(actual[worstIndex]) << ", expected " << expected[worstIndex];
}

TEST(TestRockeLayernormFwdInferenceDevice, Bf16MatchesFp64ReferenceAtTheDefaultCatalogKnobs)
{
    expectRockeLayernormMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        "bf16", /*blockThreads=*/256, /*vec=*/4, /*rows=*/8, /*columns=*/4096);
}

TEST(TestRockeLayernormFwdInferenceDevice, F16MatchesFp64ReferenceAtTheDefaultCatalogKnobs)
{
    expectRockeLayernormMatchesReference<hipdnn_data_sdk::types::half>(
        "f16", /*blockThreads=*/256, /*vec=*/4, /*rows=*/8, /*columns=*/4096);
}

TEST(TestRockeLayernormFwdInferenceDevice, MatchesFp64ReferenceOnANarrowRow)
{
    // A row width the generic (dynamic) kernel must still serve correctly: the tail past
    // full vec-width groups is where a masking bug would show.
    expectRockeLayernormMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        "bf16", /*blockThreads=*/64, /*vec=*/2, /*rows=*/3, /*columns=*/130);
}

TEST(TestRockeLayernormFwdInferenceDevice, MatchesFp64ReferenceWithARuntimeSuppliedEpsilon)
{
    KernelDefinition kernel;
    if(!findStagedRockeLayernormKernel("bf16", 256, 4, 0, 0, kernel))
    {
        reportRockeLayernormUnstaged("nothing staged for dtype=bf16 block_threads=256 vec=4 "
                                     "fast_reduce=0 cheap_reduce=0");
        return;
    }

    LayernormGraphExtras extras;
    extras.runtimeEpsilon = true;
    const GraphFixture fixture(buildRockeLayernormGraph(DataType::BFLOAT16,
                                                        {8, 4096},
                                                        1,
                                                        NormFwdPhase::NOT_SET,
                                                        ROCKE_LN_TEST_EPSILON,
                                                        extras),
                               rockeLayernormDeviceProperties());
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_INFERENCE);
    const auto prepared = handler.prepare(fixture.context(), bindingsFor(fixture.context()), kernel);
    ASSERT_NE(prepared, nullptr);

    const LayernormBuffers<hipdnn_data_sdk::types::bfloat16> buffers(8, 4096);
    auto descriptors = buffers.descriptors();
    float epsilon = ROCKE_LN_TEST_EPSILON;
    descriptors.push_back(hipdnnPluginDeviceBuffer_t{ROCKE_LN_EPSILON_UID, &epsilon});
    const Handle handle;

    handler.launch(
        handle, *prepared, descriptors.data(), static_cast<uint32_t>(descriptors.size()), nullptr);
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

    const auto actual = buffers.readOutput();
    const auto expected = buffers.reference(static_cast<double>(epsilon));
    double worstAbs = 0.0;
    for(size_t i = 0; i < actual.size(); ++i)
    {
        worstAbs = std::max(
            worstAbs,
            std::abs(static_cast<double>(static_cast<float>(actual[i])) - expected[i]));
    }
    EXPECT_LE(worstAbs, rockeLayernormAbsoluteTolerance("bf16"));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
