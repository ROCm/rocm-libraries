// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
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
 * @file TestRockeLayernormFwdTrainingEngine.cpp
 * @brief hipkernel:RockeLayernormFwdTraining across all four native seams
 *        (graph_match, kernel_match, score, dispatch), plus a real launch against this
 *        engine's own catalog kernel when one is staged for the current device, checking y
 *        and both saved f32 statistics.
 *
 * The census over what the pack SHIPS (pack/kernel counts, knobs, SDK version) lives next
 * door in TestRockeLayernormFwdTrainingPacks.cpp, mirroring the Gfx950ConvFwdAot split.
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
    return matchesGraph(ROCKE_LAYERNORM_FWD_TRAINING, context).has_value();
}

/// The inference twin's verdict on the same graph: the two engines must never both serve one.
bool matchesInference(const MatchContext& context)
{
    return matchesGraph(ROCKE_LAYERNORM_FWD_INFERENCE, context).has_value();
}

BoundTokens bindingsFor(const MatchContext& context)
{
    auto bound = matchesGraph(ROCKE_LAYERNORM_FWD_TRAINING, context);
    if(!bound.has_value())
    {
        throw std::logic_error("test graph does not match the pack it is dispatched against");
    }
    return std::move(*bound);
}

/// A kernel carrying exactly the metadata this pack's KMD declares
/// (rocke_layernorm_fwd_training.kmd.json): dtype, stats_f32, block_threads, vec,
/// fast_reduce, cheap_reduce.
KernelDefinition rockeLayernormKernel(const std::string& dtype,
                                      int64_t blockThreads = 256,
                                      int64_t vec = 4,
                                      int64_t fastReduce = 0,
                                      int64_t cheapReduce = 0,
                                      int64_t priority = 50,
                                      int64_t statsF32 = 1)
{
    KernelDefinition kernel;
    kernel.name = "rocke_layernorm2d_fwd_" + dtype + "_b" + std::to_string(blockThreads);
    kernel.priority = priority;
    kernel.metadata = {{std::string(ROCKE_LN_DTYPE_FIELD), dtype},
                       {std::string(ROCKE_LN_STATS_F32_FIELD), statsF32},
                       {std::string(ROCKE_LN_BLOCK_THREADS_FIELD), blockThreads},
                       {std::string(ROCKE_LN_VEC_FIELD), vec},
                       {std::string(ROCKE_LN_FAST_REDUCE_FIELD), fastReduce},
                       {std::string(ROCKE_LN_CHEAP_REDUCE_FIELD), cheapReduce}};
    return kernel;
}

// ---------------------------------------------------------------------------
// graph_match: what this pack accepts
// ---------------------------------------------------------------------------

/// Builds the default training graph with @p extras and checks the verdict.
bool matchesTraining(DataType dataType,
                     const std::vector<int64_t>& xDims,
                     int64_t normalizedDimCount,
                     const LayernormGraphExtras& extras = {},
                     float epsilon = ROCKE_LN_TEST_EPSILON)
{
    const GraphFixture fixture(
        buildRockeLayernormTrainingGraph(dataType, xDims, normalizedDimCount, epsilon, extras));
    return matches(fixture.context());
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, AcceptsDefaultBf16Graph)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph());
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, AcceptsF16Graph)
{
    EXPECT_TRUE(matchesTraining(DataType::HALF, {8, 4096}, 1));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, LeavesTheTrainingGraphToThisEngineAlone)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph());
    EXPECT_TRUE(matches(fixture.context()));
    EXPECT_FALSE(matchesInference(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsInferencePhase)
{
    LayernormGraphExtras extras;
    extras.withMean = true;
    extras.withInvVariance = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::INFERENCE, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsNotSetPhase)
{
    LayernormGraphExtras extras;
    extras.withMean = true;
    extras.withInvVariance = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::NOT_SET, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsTrainingPhaseWithoutStatistics)
{
    const GraphFixture fixture(
        buildRockeLayernormGraph(DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::TRAINING));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsTrainingPhaseSavingOnlyTheMean)
{
    LayernormGraphExtras extras;
    extras.withMean = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::TRAINING, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsTrainingPhaseSavingOnlyTheInvVariance)
{
    LayernormGraphExtras extras;
    extras.withInvVariance = true;
    const GraphFixture fixture(buildRockeLayernormGraph(
        DataType::BFLOAT16, {8, 4096}, 1, NormFwdPhase::TRAINING, ROCKE_LN_TEST_EPSILON, extras));
    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, AcceptsStatisticsInTheActivationDtype)
{
    // The catalog's `stats_f32 == 0` kernels store the statistics in x's dtype.
    LayernormGraphExtras extras;
    extras.statsDataType = DataType::BFLOAT16;
    EXPECT_TRUE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
    extras.statsDataType = DataType::HALF;
    EXPECT_TRUE(matchesTraining(DataType::HALF, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsStatisticsInAnotherHalfDtype)
{
    // Neither f32 nor x's own dtype: no kernel stores that.
    LayernormGraphExtras extras;
    extras.statsDataType = DataType::HALF;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
    extras.statsDataType = DataType::BFLOAT16;
    EXPECT_FALSE(matchesTraining(DataType::HALF, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsMeanAndInvVarianceInDifferentDtypes)
{
    // One kernel writes both statistics in one dtype.
    LayernormGraphExtras extras;
    extras.invVarianceDataType = DataType::BFLOAT16; // mean stays f32.
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsStatisticsThatAreNotOnePerRow)
{
    LayernormGraphExtras extras;
    extras.meanDims = std::vector<int64_t>{8, 4096}; // per element, not per row.
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));

    LayernormGraphExtras invVariance;
    invVariance.invVarianceDims = std::vector<int64_t>{4, 1};
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, invVariance));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsAMeanTensorOfAnotherRank)
{
    LayernormGraphExtras extras;
    extras.meanDims = std::vector<int64_t>{8};
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsAStridedMean)
{
    LayernormGraphExtras extras;
    extras.meanDims = std::vector<int64_t>{8, 1};
    extras.meanStrides = std::vector<int64_t>{2, 1}; // every other row's slot.
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsAVirtualStatistic)
{
    LayernormGraphExtras extras;
    extras.virtualMean = true;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsUnsupportedFp32Dtype)
{
    EXPECT_FALSE(matchesTraining(DataType::FLOAT, {8, 4096}, 1));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsGammaDtypeMismatchedWithX)
{
    LayernormGraphExtras extras;
    extras.scaleDataType = DataType::FLOAT;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsBetaDtypeMismatchedWithX)
{
    LayernormGraphExtras extras;
    extras.biasDataType = DataType::HALF;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsGammaShapeMismatchedWithNormalizedAxes)
{
    LayernormGraphExtras extras;
    extras.scaleDims = std::vector<int64_t>{2048}; // x's normalized axis is 4096 wide.
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsBetaShapeMismatchedWithNormalizedAxes)
{
    LayernormGraphExtras extras;
    extras.biasDims = std::vector<int64_t>{2048};
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsNonPackedXLayout)
{
    LayernormGraphExtras extras;
    // A row stride wider than the column count: x is a view into a larger buffer, not
    // packed -- the dynamic kernel has no stride argument to serve this.
    extras.xStrides = std::vector<int64_t>{8192, 1};
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsNonPackedYLayout)
{
    LayernormGraphExtras extras;
    extras.yStrides = std::vector<int64_t>{8192, 1};
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsVirtualXOperand)
{
    LayernormGraphExtras extras;
    extras.virtualX = true;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsOperandsWithoutDeclaredVectorAlignment)
{
    LayernormGraphExtras extras;
    extras.alignment = 2; // Below the 16-byte vector alignment x, gamma, beta and y must declare.
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsNonFiniteBakedEpsilon)
{
    EXPECT_FALSE(matchesTraining(
        DataType::BFLOAT16, {8, 4096}, 1, {}, std::numeric_limits<float>::quiet_NaN()));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsNegativeBakedEpsilon)
{
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, {}, -1e-5F));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, AcceptsRuntimeSuppliedEpsilon)
{
    LayernormGraphExtras extras;
    extras.runtimeEpsilon = true;
    EXPECT_TRUE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsGraphsWithMoreThanOneNode)
{
    LayernormGraphExtras extras;
    extras.secondNode = true;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsOverrideShapeEnabledGraphs)
{
    LayernormGraphExtras extras;
    extras.overrideShapeEnabled = true;
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, AcceptsMultiAxisNormalizationOverARank3Input)
{
    // x: [batch, D0, D1]; the last two axes are normalized together, so the statistics are
    // {batch, 1, 1}.
    EXPECT_TRUE(matchesTraining(DataType::BFLOAT16, {4, 16, 32}, 2));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, RejectsMultiAxisStatisticsThatKeepANormalizedAxis)
{
    LayernormGraphExtras extras;
    extras.meanDims = std::vector<int64_t>{4, 16, 1}; // only the last axis reduced.
    EXPECT_FALSE(matchesTraining(DataType::BFLOAT16, {4, 16, 32}, 2, extras));
}

TEST(TestRockeLayernormFwdTrainingGraphMatch, BindsRowsColumnsAndBothStatistics)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16, {8, 4096}));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_TRAINING_ROWS_TOKEN), 8);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_TRAINING_COLUMNS_TOKEN), 4096);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_TRAINING_MEAN_TOKEN), ROCKE_LN_MEAN_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_TRAINING_INV_VARIANCE_TOKEN),
              ROCKE_LN_INV_VARIANCE_UID);
}

// ---------------------------------------------------------------------------
// kernel_match: which catalog kernels serve a matched graph
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdTrainingKernelMatch, MatchesAKernelOfTheSameDtype)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_FWD_TRAINING, fixture.context(), rockeLayernormKernel("bf16"), bound));
}

TEST(TestRockeLayernormFwdTrainingKernelMatch, RejectsAKernelOfADifferentDtype)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_FALSE(matchesKernel(
        ROCKE_LAYERNORM_FWD_TRAINING, fixture.context(), rockeLayernormKernel("f16"), bound));
}

TEST(TestRockeLayernormFwdTrainingKernelMatch, IsIndifferentToBlockSizeVecAndReductionKnobs)
{
    // Every knob combination for a (dtype, statistics dtype) is an equally valid serving
    // kernel -- score, not kernel_match, is what ranks them (plan §2.3: "kernel_match: dtype
    // I/O, stats_f32, smv == 1").
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::HALF));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_FWD_TRAINING,
                              fixture.context(),
                              rockeLayernormKernel("f16", 1024, 8, 1, 1),
                              bound));
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_FWD_TRAINING,
                              fixture.context(),
                              rockeLayernormKernel("f16", 64, 2, 0, 0),
                              bound));
}

TEST(TestRockeLayernormFwdTrainingKernelMatch, PicksTheKernelWhoseStatisticsDtypeMatchesTheGraphs)
{
    // f32 statistics (hipDNN's training forward) take the stats_f32 == 1 kernels only ...
    const GraphFixture f32Fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto f32Bound = bindingsFor(f32Fixture.context());
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_FWD_TRAINING,
                              f32Fixture.context(),
                              rockeLayernormKernel("bf16", 256, 4, 0, 0, 50, /*statsF32=*/1),
                              f32Bound));
    EXPECT_FALSE(matchesKernel(ROCKE_LAYERNORM_FWD_TRAINING,
                               f32Fixture.context(),
                               rockeLayernormKernel("bf16", 256, 4, 0, 0, 50, /*statsF32=*/0),
                               f32Bound));

    // ... and statistics in x's dtype the stats_f32 == 0 ones.
    LayernormGraphExtras extras;
    extras.statsDataType = DataType::BFLOAT16;
    const GraphFixture ioFixture(buildRockeLayernormTrainingGraph(
        DataType::BFLOAT16, {8, 4096}, 1, ROCKE_LN_TEST_EPSILON, extras));
    const auto ioBound = bindingsFor(ioFixture.context());
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_FWD_TRAINING,
                              ioFixture.context(),
                              rockeLayernormKernel("bf16", 256, 4, 0, 0, 50, /*statsF32=*/0),
                              ioBound));
    EXPECT_FALSE(matchesKernel(ROCKE_LAYERNORM_FWD_TRAINING,
                               ioFixture.context(),
                               rockeLayernormKernel("bf16", 256, 4, 0, 0, 50, /*statsF32=*/1),
                               ioBound));
}

// ---------------------------------------------------------------------------
// score: how survivors are ranked
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdTrainingScore, ReflectsTheKernelsOwnPriorityField)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    const auto higher = rockeLayernormKernel("bf16", 256, 4, 0, 0, /*priority=*/90);
    const auto lower = rockeLayernormKernel("bf16", 64, 2, 0, 0, /*priority=*/10);
    EXPECT_GT(scoreKernel(ROCKE_LAYERNORM_FWD_TRAINING, fixture.context(), higher, bound),
              scoreKernel(ROCKE_LAYERNORM_FWD_TRAINING, fixture.context(), lower, bound));
}

TEST(TestRockeLayernormFwdTrainingScore, IsDeterministicForTheSameKernel)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    const auto kernel = rockeLayernormKernel("bf16");
    EXPECT_EQ(scoreKernel(ROCKE_LAYERNORM_FWD_TRAINING, fixture.context(), kernel, bound),
              scoreKernel(ROCKE_LAYERNORM_FWD_TRAINING, fixture.context(), kernel, bound));
}

// ---------------------------------------------------------------------------
// dispatch: workspace and the matcher-vs-dispatch contract, without a device
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormFwdTrainingDispatch, NeedsNoWorkspace)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_TRAINING);
    const auto bound = bindingsFor(fixture.context());

    // The dynamic kernel reduces entirely in registers and LDS, one block per row, and
    // writes its statistics straight to the outputs: no workspace at any knob combination. Answered from metadata alone, no loader involved.
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), bound, rockeLayernormKernel("bf16")), 0U);
    EXPECT_EQ(handler.workspaceBytes(
                  fixture.context(), bound, rockeLayernormKernel("bf16", 1024, 8, 1, 1)),
              0U);
}

TEST(TestRockeLayernormFwdTrainingDispatch, RefusesToPrepareWithoutTheMatchersBindings)
{
    const GraphFixture fixture(buildRockeLayernormTrainingGraph(DataType::BFLOAT16));
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_TRAINING);

    // Binding lookup throws on a missing token before anything opens an archive or touches
    // the graph's node a second time.
    EXPECT_THROW(handler.prepare(fixture.context(), BoundTokens{}, rockeLayernormKernel("bf16")),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// ---------------------------------------------------------------------------
// dispatch on device: a real launch out of the staged catalog
// ---------------------------------------------------------------------------

/// Host and device X, Gamma, Beta, Y, Mean and InvVariance for one LayerNorm training
/// forward, freed on scope exit. @p S is the statistics' type: float for the f32 kernels, T for
/// the ones saving x's dtype.
///
/// Values are eighths times a power of two, exact in bf16's 8 mantissa bits, so the only
/// error the comparison can see is the kernel's reduction and rsqrt, not quantization of
/// the inputs this harness picked.
template <typename T, typename S>
class LayernormTrainingBuffers
{
public:
    LayernormTrainingBuffers(int64_t rows, int64_t columns)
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
            _gamma[static_cast<size_t>(column)] = T(0.5F + static_cast<float>(column % 4) * 0.25F);
            _beta[static_cast<size_t>(column)] = T(static_cast<float>(column % 3) * 0.0625F);
        }

        const auto rowBytes = static_cast<size_t>(rows) * sizeof(S);
        EXPECT_EQ(hipSuccess, hipMalloc(&_xDevice, _x.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_gammaDevice, _gamma.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_betaDevice, _beta.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_yDevice, _x.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&_meanDevice, rowBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_invVarianceDevice, rowBytes));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_xDevice, _x.data(), _x.size() * sizeof(T), hipMemcpyHostToDevice));
        EXPECT_EQ(
            hipSuccess,
            hipMemcpy(
                _gammaDevice, _gamma.data(), _gamma.size() * sizeof(T), hipMemcpyHostToDevice));
        EXPECT_EQ(
            hipSuccess,
            hipMemcpy(_betaDevice, _beta.data(), _beta.size() * sizeof(T), hipMemcpyHostToDevice));
        // NaN-filled outputs, so an element the kernel never wrote fails the comparison.
        EXPECT_EQ(hipSuccess, hipMemset(_yDevice, 0xFF, _x.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMemset(_meanDevice, 0xFF, rowBytes));
        EXPECT_EQ(hipSuccess, hipMemset(_invVarianceDevice, 0xFF, rowBytes));
    }

    ~LayernormTrainingBuffers()
    {
        static_cast<void>(hipFree(_xDevice));
        static_cast<void>(hipFree(_gammaDevice));
        static_cast<void>(hipFree(_betaDevice));
        static_cast<void>(hipFree(_yDevice));
        static_cast<void>(hipFree(_meanDevice));
        static_cast<void>(hipFree(_invVarianceDevice));
    }

    LayernormTrainingBuffers(const LayernormTrainingBuffers&) = delete;
    LayernormTrainingBuffers& operator=(const LayernormTrainingBuffers&) = delete;

    std::vector<hipdnnPluginDeviceBuffer_t> descriptors() const
    {
        return {hipdnnPluginDeviceBuffer_t{ROCKE_LN_X_UID, _xDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_SCALE_UID, _gammaDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BIAS_UID, _betaDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_Y_UID, _yDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_MEAN_UID, _meanDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_INV_VARIANCE_UID, _invVarianceDevice}};
    }

    std::vector<T> readY() const
    {
        std::vector<T> result(_x.size());
        EXPECT_EQ(
            hipSuccess,
            hipMemcpy(result.data(), _yDevice, result.size() * sizeof(T), hipMemcpyDeviceToHost));
        return result;
    }

    /// The saved statistic as doubles, in the dtype it was stored in.
    std::vector<double> readRowStat(const S* device) const
    {
        std::vector<S> raw(static_cast<size_t>(_rows));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(raw.data(), device, raw.size() * sizeof(S), hipMemcpyDeviceToHost));
        std::vector<double> result;
        for(const auto value : raw)
        {
            result.push_back(static_cast<double>(static_cast<float>(value)));
        }
        return result;
    }

    std::vector<double> readMean() const
    {
        return readRowStat(_meanDevice);
    }

    std::vector<double> readInvVariance() const
    {
        return readRowStat(_invVarianceDevice);
    }

    struct Reference
    {
        std::vector<double> y;
        std::vector<double> mean;
        std::vector<double> invVariance;
    };

    /// fp64 throughout, from the quantised inputs actually launched: per row
    /// mean, inv_variance = 1/sqrt(var + eps), and y = (x - mean) * inv_variance * gamma + beta.
    Reference reference(double epsilon) const
    {
        Reference expected;
        expected.y.resize(_x.size());
        for(int64_t row = 0; row < _rows; ++row)
        {
            const auto at = [&](int64_t column) {
                return static_cast<double>(
                    static_cast<float>(_x[static_cast<size_t>(row * _columns + column)]));
            };
            double sum = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                sum += at(column);
            }
            const double mean = sum / static_cast<double>(_columns);
            double variance = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                const double centered = at(column) - mean;
                variance += centered * centered;
            }
            variance /= static_cast<double>(_columns);
            const double invStd = 1.0 / std::sqrt(variance + epsilon);
            expected.mean.push_back(mean);
            expected.invVariance.push_back(invStd);
            for(int64_t column = 0; column < _columns; ++column)
            {
                const double gamma
                    = static_cast<double>(static_cast<float>(_gamma[static_cast<size_t>(column)]));
                const double beta
                    = static_cast<double>(static_cast<float>(_beta[static_cast<size_t>(column)]));
                expected.y[static_cast<size_t>(row * _columns + column)]
                    = (at(column) - mean) * invStd * gamma + beta;
            }
        }
        return expected;
    }

private:
    int64_t _rows;
    int64_t _columns;
    std::vector<T> _x;
    std::vector<T> _gamma;
    std::vector<T> _beta;
    T* _xDevice = nullptr;
    T* _gammaDevice = nullptr;
    T* _betaDevice = nullptr;
    T* _yDevice = nullptr;
    S* _meanDevice = nullptr;
    S* _invVarianceDevice = nullptr;
};

/// VALIDATE_TOL from rocke/library/benchmarks/common/norm_bench_common.py for y: the same
/// absolute-error gate the rocke parity/validate harness uses for this kernel family. The
/// statistics are f32 end to end, so they are held to a tight relative bound instead.
double rockeLayernormAbsoluteTolerance(const std::string& dtype)
{
    return dtype == "f16" ? 5e-3 : 4e-2;
}

/// Relative bound on a saved statistic: f32 ones differ from fp64 only by reduction order; ones
/// stored in x's dtype also carry that dtype's rounding (2^-8 for bf16, 2^-11 for f16).
template <typename S>
double statisticRelativeTolerance(const std::string& dtype)
{
    if constexpr(std::is_same_v<S, float>)
    {
        return 1e-4;
    }
    return dtype == "f16" ? 4e-3 : 1e-2;
}

/// Launches one prepared dispatch and checks y, mean and inv_variance against fp64.
template <typename T, typename S>
void launchAndCheck(const std::string& dtype,
                    const GraphFixture& fixture,
                    const KernelDefinition& kernel,
                    int64_t rows,
                    int64_t columns,
                    float epsilon,
                    bool runtimeEpsilon)
{
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_FWD_TRAINING);
    const auto prepared
        = handler.prepare(fixture.context(), bindingsFor(fixture.context()), kernel);
    ASSERT_NE(prepared, nullptr);

    const LayernormTrainingBuffers<T, S> buffers(rows, columns);
    auto descriptors = buffers.descriptors();
    float runtimeValue = epsilon;
    if(runtimeEpsilon)
    {
        descriptors.push_back(hipdnnPluginDeviceBuffer_t{ROCKE_LN_EPSILON_UID, &runtimeValue});
    }
    const Handle handle;

    handler.launch(
        handle, *prepared, descriptors.data(), static_cast<uint32_t>(descriptors.size()), nullptr);
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

    const auto expected = buffers.reference(static_cast<double>(epsilon));

    const auto y = buffers.readY();
    ASSERT_EQ(y.size(), expected.y.size());
    double worstAbs = 0.0;
    size_t worstIndex = 0;
    for(size_t i = 0; i < y.size(); ++i)
    {
        const auto got = static_cast<double>(static_cast<float>(y[i]));
        const double error = std::isfinite(got) ? std::abs(got - expected.y[i])
                                                : std::numeric_limits<double>::infinity();
        if(error > worstAbs)
        {
            worstAbs = error;
            worstIndex = i;
        }
    }
    EXPECT_LE(worstAbs, rockeLayernormAbsoluteTolerance(dtype))
        << "y at element " << worstIndex << ": got " << static_cast<float>(y[worstIndex])
        << ", expected " << expected.y[worstIndex];

    const auto expectStatistic = [&](const char* name,
                                     const std::vector<double>& actual,
                                     const std::vector<double>& wanted) {
        ASSERT_EQ(actual.size(), wanted.size());
        for(size_t row = 0; row < actual.size(); ++row)
        {
            const double got = actual[row];
            const double scale = std::max(std::abs(wanted[row]), 1.0);
            EXPECT_TRUE(std::isfinite(got)
                        && std::abs(got - wanted[row])
                               <= statisticRelativeTolerance<S>(dtype) * scale)
                << name << " of row " << row << ": got " << got << ", expected " << wanted[row];
        }
    };
    expectStatistic("mean", buffers.readMean(), expected.mean);
    expectStatistic("inv_variance", buffers.readInvVariance(), expected.invVariance);
}

template <typename T, typename S = float>
void expectRockeLayernormTrainingMatchesReference(const std::string& dtype,
                                                  int64_t blockThreads,
                                                  int64_t vec,
                                                  int64_t rows,
                                                  int64_t columns,
                                                  float epsilon = ROCKE_LN_TEST_EPSILON,
                                                  bool runtimeEpsilon = false)
{
    KernelDefinition kernel;
    constexpr bool STATS_F32 = std::is_same_v<S, float>;
    if(!findStagedRockeLayernormKernel(
           dtype, blockThreads, vec, 0, 0, kernel, ROCKE_LAYERNORM_FWD_TRAINING, STATS_F32 ? 1 : 0))
    {
        reportRockeLayernormUnstaged("nothing staged for dtype=" + dtype
                                     + " stats_f32=" + std::to_string(STATS_F32 ? 1 : 0)
                                     + " block_threads=" + std::to_string(blockThreads) + " vec="
                                     + std::to_string(vec) + " fast_reduce=0 cheap_reduce=0");
        return;
    }

    LayernormGraphExtras extras;
    extras.runtimeEpsilon = runtimeEpsilon;
    const auto dataType = dtype == "f16" ? DataType::HALF : DataType::BFLOAT16;
    extras.statsDataType = STATS_F32 ? DataType::FLOAT : dataType;
    const GraphFixture fixture(
        buildRockeLayernormTrainingGraph(dataType, {rows, columns}, 1, epsilon, extras),
        rockeLayernormDeviceProperties());
    launchAndCheck<T, S>(dtype, fixture, kernel, rows, columns, epsilon, runtimeEpsilon);
}

TEST(TestRockeLayernormFwdTrainingDevice, Bf16MatchesFp64ReferenceAtTheDefaultCatalogKnobs)
{
    expectRockeLayernormTrainingMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        "bf16", /*blockThreads=*/256, /*vec=*/4, /*rows=*/8, /*columns=*/4096);
}

TEST(TestRockeLayernormFwdTrainingDevice, F16MatchesFp64ReferenceAtTheDefaultCatalogKnobs)
{
    expectRockeLayernormTrainingMatchesReference<hipdnn_data_sdk::types::half>(
        "f16", /*blockThreads=*/256, /*vec=*/4, /*rows=*/8, /*columns=*/4096);
}

TEST(TestRockeLayernormFwdTrainingDevice, Bf16StatisticsInTheActivationDtypeMatchFp64Reference)
{
    using bf16 = hipdnn_data_sdk::types::bfloat16;
    expectRockeLayernormTrainingMatchesReference<bf16, bf16>(
        "bf16", /*blockThreads=*/256, /*vec=*/4, /*rows=*/8, /*columns=*/4096);
}

TEST(TestRockeLayernormFwdTrainingDevice, F16StatisticsInTheActivationDtypeMatchFp64Reference)
{
    using f16 = hipdnn_data_sdk::types::half;
    expectRockeLayernormTrainingMatchesReference<f16, f16>(
        "f16", /*blockThreads=*/256, /*vec=*/4, /*rows=*/8, /*columns=*/4096);
}

TEST(TestRockeLayernormFwdTrainingDevice, MatchesFp64ReferenceOnANarrowRow)
{
    // A row width the generic (dynamic) kernel must still serve correctly: the tail past
    // full vec-width groups is where a masking bug would show, and the last row's statistics
    // are the ones a bad row index would clobber.
    expectRockeLayernormTrainingMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        "bf16", /*blockThreads=*/64, /*vec=*/2, /*rows=*/3, /*columns=*/130);
}

TEST(TestRockeLayernormFwdTrainingDevice, MatchesFp64ReferenceWithARuntimeSuppliedEpsilon)
{
    expectRockeLayernormTrainingMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        "bf16",
        /*blockThreads=*/256,
        /*vec=*/4,
        /*rows=*/8,
        /*columns=*/4096,
        ROCKE_LN_TEST_EPSILON,
        /*runtimeEpsilon=*/true);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
