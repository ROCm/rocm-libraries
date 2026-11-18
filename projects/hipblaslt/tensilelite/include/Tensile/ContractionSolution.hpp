/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <Tensile/Tensile.hpp>

#include <Tensile/Activation.hpp>
#include <Tensile/CachingLibrary.hpp>
#include <Tensile/ContractionProblem_fwd.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/EnumStrings.hpp>
#include <Tensile/CustomArgSemantic.hpp>
#include <Tensile/MXScaleFormat.hpp>
#include <Tensile/StreamK.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/ReadMostlyMap.hpp>
#include <Tensile/Task.hpp>
#include <Tensile/Utils.hpp>

#include "origami/origami.hpp"
#include "origami/streamk.hpp"

#include <tensilelitehost/export.h>

#define TENSILE_COMMON_KERNEL_ARGS_SIZE 16

namespace TensileLite
{
    // A kernel in the main kernel's code object, named <main>_<kind>.
    struct CustomPostKernel
    {
        CustomPostKernelKind             kind = CustomPostKernelKind::StreamKReduce;
        // New post-kernel fields or semantics need a version bump: the msgpack
        // reader ignores unknown keys.
        int                              version = 1;
        std::string                      name;
        std::vector<CustomArgDefinition> args;
        dim3                             threads{0, 0, 0};
        vector3<CustomGridSize> grid{CustomGridSize::One, CustomGridSize::One, CustomGridSize::One};
        // Workgroups per tile for the TilesBands grid.
        size_t bands = 1;
    };

    struct CustomKernel
    {
        // Every member needs a default: mapOptional leaves absent keys untouched, so an
        // incomplete logic file would otherwise deserialize into indeterminate values.
        std::string name;
        std::vector<CustomArgDefinition> args;
        dim3 macrotile{0, 0, 0};
        dim3 threads{0, 0, 0};
        vector3<CustomGridSize> grid{CustomGridSize::One, CustomGridSize::One, CustomGridSize::One};
        CustomWorkspaceType workspaceType = CustomWorkspaceType::None;
        size_t workspaceSizePerElemC      = 0;
        size_t workspaceSizePerElemBias   = 0;
        // True when this CustomKernel was auto-populated for a Tensile-generated
        // kernel (vs. a hand-written custom kernel).  Generated kernels still
        // rely on sizeMapping for workspace/Stream-K decisions, so several code
        // paths must treat them like the legacy non-custom case.
        bool generated = false;
        // Workgroups this kernel can keep resident per CU, captured from its
        // static resource usage. 0 means not recorded. Only the rocRoller
        // Stream-K grid reads it (see rocRollerStreamKGrid).
        size_t occupancy = 0;
        // Declared by a hand-written kernel that reduces every row of D in the
        // same order. A data-parallel RR_GEMM kernel runs without it. Other
        // hand-written kernels are refused while uniform summation order is on.
        bool uniformSummationOrder = false;
        // Declared by a rocRoller kernel: the K-loop unroll it was generated
        // with (rocRoller's prefetchInFlight). 0 means not declared, and
        // hipBLASLt's rocRoller-off selector never picks such a kernel.
        int unroll = 0;
        // Stream-K reduction modes the kernel implements.
        std::vector<CustomReductionMode> streamKReductions{CustomReductionMode::Tree};
        // Kernels launched after this one, in order. Requires persistent loop
        // argument layout 3.
        std::vector<CustomPostKernel> postKernels;
    };
  
    // Elements in one slot of the GSU (MBSK) reduction buffer. Usage there is
    // synchronizerSizePerWG * numTiles * batch, tens of thousands on the shapes
    // MBSK is selected for. A grouped GEMM is handed the slot at its problem
    // index and bounded by it; a non-grouped GEMM is handed the base and bounded
    // by the whole buffer (this * SynchronizerGroupedSlots). A solution over its
    // bound is not selected (SynchronizerSizeCheck, both in ContractionSolution
    // and in the predicate of the same name).
    //
    // Must stay in sync with _rocblaslt_handle::c_syncGsuSlotElements.
    constexpr uint32_t GsuSynchronizerElements = 409600;

    // Slots in the GSU buffer, and so the problems a grouped GEMM can be given
    // private regions for. A wider group cannot be isolated per problem, so no
    // solution that uses these flags may be selected for it.
    //
    // Must stay in sync with _rocblaslt_handle::c_syncGsuSlots.
    constexpr uint32_t SynchronizerGroupedSlots = 16;

    // Elements in one Stream-K flag region: one flag per Stream-K workgroup,
    // indexed by workgroup id on the static path and by partial-tile index on
    // the dynamic-queue ones, which spend the leading elements on the per-XCD
    // work-queue counters and so fit fewer. A grid past its bound writes into
    // the next region, so getSKGrid clamps it. skGrid defaults to the CU count
    // and TENSILE_STREAMK_GRID_MULTIPLIER scales it.
    //
    // Must stay in sync with _rocblaslt_handle::c_syncSkSlotElements.
    constexpr uint32_t StreamKFlagElements = 2048;

    template <typename TAct>
    struct DeviceUserArguments
    {
        uint32_t m;
        uint32_t n;
        uint32_t batch;
        uint32_t k;
        void*    d;
        void*    c;
        void*    a;
        void*    b;
        uint32_t strideD1;
        uint32_t strideD2;
        uint32_t strideC1;
        uint32_t strideC2;
        uint32_t strideA1;
        uint32_t strideA2;
        uint32_t strideB1;
        uint32_t strideB2;
        int8_t   alpha[16];
        int8_t   beta[16];
        void*    scaleA;
        void*    scaleB;
        void*    scaleC;
        void*    scaleD;
        void*    scaleAlphaVec;
        void*    bias;
        int      biasType;
        uint32_t reserved;
        void*    e;
        uint32_t strideE1;
        uint32_t strideE2;
        TAct     act0;
        TAct     act1;
        int      activationType;
    } __attribute__((packed));

    struct PerfModel
    {
        double clock            = std::numeric_limits<double>::quiet_NaN();
        double memClock         = std::numeric_limits<double>::quiet_NaN();
        double peakGFlops       = std::numeric_limits<double>::quiet_NaN();
        double memBandwidthMBps = std::numeric_limits<double>::quiet_NaN();
        double l2ReadBwMul      = std::numeric_limits<double>::quiet_NaN();
        double gFlops           = std::numeric_limits<double>::quiet_NaN();
        double readEff          = 0.0;
        double l2ReadHitRate    = 0.0;
        double l2WriteHitRate   = 0.0;
        int    CUs              = 0;
    };

    extern TENSILELITEHOST_EXPORT PerfModel perf;

    struct BufferLoadCheckPacket
    {
        size_t shiftPtrElemA;
        size_t shiftPtrElemB;
        size_t depthUorMT0;
        size_t depthUorMT1;
    };

    struct GL2PrefetchSAddrCheckPacket
    {
        bool   tluA;
        bool   tluB;
        size_t depthUA;
        size_t depthUB;
        // MacroTile times ClusterDim on that side: the cluster prefetches every
        // tile it consumes, not just its own.
        size_t clusterMT0;
        size_t clusterMT1;
        // MX scales: MXBlock 0 means the kernel prefetches no scales on that side.
        size_t depthU;
        size_t matrixInstK;
        size_t mxBlockA;
        size_t mxBlockB;
        size_t mxBlockFreeA;
        size_t mxBlockFreeB;
        // Sparse metadata, prefetched only when it is loaded through TDM.
        bool   metadata;
        bool   tluMetadata;
        size_t depthUMetadata;
        size_t clusterMTMetadata;
    };

    // None selects ordinary GEMM; DataParallel and StreamK use persistent workgroups.
    enum class TileProcessingStrategy
    {
        None,
        DataParallel,
        StreamK,
        Count,
    };

    template <>
    struct EnumStringTraits<TileProcessingStrategy>
    {
        static constexpr std::string_view typeName = "TileProcessingStrategy";
        static constexpr auto entries = std::to_array<EnumStringEntry<TileProcessingStrategy>>(
            {
                {TileProcessingStrategy::None, "None"},
                {TileProcessingStrategy::DataParallel, "DataParallel"},
                {TileProcessingStrategy::StreamK, "StreamK"},
            });
    };

    static_assert(EnumStrings<TileProcessingStrategy>::size()
                  == static_cast<std::size_t>(TileProcessingStrategy::Count));

    inline char const* toString(StreamK::WorkAssignment assignment)
    {
        switch(assignment)
        {
        case StreamK::WorkAssignment::StaticGrid: return "StaticGrid";
        case StreamK::WorkAssignment::DynamicWorkQueue: return "DynamicWorkQueue";
        case StreamK::WorkAssignment::Hybrid: return "Hybrid";
        }
        throw std::runtime_error("Invalid WorkAssignment");
    }

    inline StreamK::WorkAssignment parseWorkAssignment(std::string const& name)
    {
        for(auto assignment : {StreamK::WorkAssignment::StaticGrid,
                               StreamK::WorkAssignment::DynamicWorkQueue,
                               StreamK::WorkAssignment::Hybrid})
            if(name == toString(assignment))
                return assignment;
        throw std::runtime_error("Invalid WorkAssignment");
    }

    struct SizeMapping
    {
        int                     a2aSubRounds     = 1;
        bool                    activationFused  = true;
        int                     adaptiveGemm     = 0;
        int                     adaptiveGemmGSUA = 0;
        int                     adaptiveGemmNTAB = 0;
        bool                    BufferLoad       = true;
        bool                    BufferStore      = true;
        dim3                    clusterDim{1, 1, 1};
        int                     CUOccupancy                            = 0;
        int                     customMainLoopScheduling               = 0;
        size_t                  depthU                                 = 0;
        bool                    DirectToLdsA                           = false;
        bool                    DirectToLdsB                           = false;
        bool                    DirectToVgprA                          = false;
        bool                    DirectToVgprB                          = false;
        bool                    enableLDSTrA                           = false;
        bool                    enableLDSTrB                           = false;
        int                     expertSchedulingMode                   = 0;
        int                     globalAccumulation                     = 0;
        int16_t                 globalSplitU                           = 0;
        bool                    globalSplitUCoalesced                  = false;
        // The FAST_ACCUM variant of the library this solution belongs to, -1 when its
        // problem type has none. A launch by solution index checks it, because that
        // path evaluates no predicate.
        int                     wmmaHighPrecisionVariant               = -1;
        size_t                  globalSplitUPGR                        = 0;
        bool                    globalSplitUWorkGroupMappingRoundRobin = false;
        size_t                  grvwA                                  = 1;
        size_t                  grvwB                                  = 1;
        size_t                  gwvwC                                  = 1;
        size_t                  gwvwD                                  = 1;
        int                     HalfPLR                                = 0;
        bool                    hasTemporalHint                        = false;
        int                     LocalSplitU                            = 1;
        dim3                    macroTile;
        int                     magicDivAlg            = 1;
        int                     MathClocksUnrolledLoop = 0;
        std::array<int, 4>      matrixInstruction{};
        int                     Multicast                  = 0;
        int                     nonTemporalA               = 0;
        int                     nonTemporalB               = 0;
        int                     NonTemporalD               = 0;
        int                     NumLoadsCoalescedA         = 0;
        int                     NumLoadsCoalescedB         = 0;
        bool                    OneLDSBuffer               = false;
        size_t                  packBatchDims              = 0;
        int                     packSummationDims          = 0;
        int                     persistentKernel           = 0;
        bool                    persistentKernelAlongBatch = false;
        int                     prefetchAcrossPersistent   = 0;
        int                     PrefetchGL2                = 0;
        int                     PrefetchGlobalRead         = 2;
        int                     PrefetchLocalRead          = 1;
        bool                    sourceKernel               = false;
        bool                    SourceSwap                 = false;
        size_t                  staggerStrideShift         = 0;
        size_t                  staggerU                   = 0;
        size_t                  staggerUMapping            = 0;
        int                     streamKAtomic              = 0;
        size_t                  synchronizerSizePerWG      = 0;
        int                     TDMFuse                    = 0;
        int                     TDMInst                    = 0;
        int                     temporalHintA              = 0;
        int                     temporalHintB              = 0;
        int                     temporalHintD              = 0;
        dim3                    threadTile{0, 0, 0};
        TileProcessingStrategy  tileProcessingStrategy        = TileProcessingStrategy::None;
        int                     UnrollLoopSwapGlobalReadOrder = 0;
        int                     UnrollMajorLDSA               = -1;
        int                     UnrollMajorLDSB               = -1;
        bool                    useSubtileImpl                = false;
        int                     VectorWidthA                  = 1;
        int                     VectorWidthB                  = 1;
        int                     WavefrontSize                 = 0;
        std::array<int, 2>      waveGroup{};
        size_t                  waveNum                  = 0;
        int                     WaveSeparateGlobalReadA  = 0;
        int                     WaveSeparateGlobalReadB  = 0;
        StreamK::WorkAssignment workAssignment           = StreamK::WorkAssignment::StaticGrid;
        int                     workGroupMapping         = 0;
        int                     workGroupMappingXCC      = 0;
        int                     workGroupMappingXCCGroup = 0;
        dim3                    workGroupSize{0, 0, 0};
        size_t                  workspaceSizePerElemBias = 0;
        size_t                  workspaceSizePerElemC    = 0;

        int cacheHintA() const
        {
            return hasTemporalHint ? (temporalHintA == 1 || temporalHintA == 3 ? 4 : 0)
                                   : nonTemporalA;
        }

        int cacheHintB() const
        {
            return hasTemporalHint ? (temporalHintB == 1 || temporalHintB == 3 ? 4 : 0)
                                   : nonTemporalB;
        }

        // TH 3 is LU (last use, non-temporal) on loads but WB (high-priority temporal, kept dirty) on stores.
        int cacheHintD() const
        {
            return hasTemporalHint ? (temporalHintD == 1 ? 4 : 0) : NonTemporalD;
        }

        bool hasDynamicAssignment() const
        {
            return isPersistent() && workAssignment == StreamK::WorkAssignment::DynamicWorkQueue;
        }

        bool hasHybridAssignment() const
        {
            return isPersistent() && workAssignment == StreamK::WorkAssignment::Hybrid;
        }

        bool hasStaticAssignment() const
        {
            return isPersistent() && workAssignment == StreamK::WorkAssignment::StaticGrid;
        }

        bool isPersistent() const
        {
            return tileProcessingStrategy != TileProcessingStrategy::None;
        }

        bool isPersistentDataParallel() const
        {
            return tileProcessingStrategy == TileProcessingStrategy::DataParallel;
        }

        bool isStreamK() const
        {
            return tileProcessingStrategy == TileProcessingStrategy::StreamK;
        }

        bool requiresPartialReduction() const
        {
            return isStreamK() && streamKAtomic == 0;
        }

        void validateExecutionPolicy() const
        {
            if(streamKAtomic < 0 || streamKAtomic > 1)
                throw std::runtime_error("StreamKAtomic must be 0 or 1");
            if(!isStreamK() && streamKAtomic)
                throw std::runtime_error("StreamKAtomic requires TileProcessingStrategy=StreamK");
            if(isPersistentDataParallel() && workAssignment != StreamK::WorkAssignment::StaticGrid)
                throw std::runtime_error(std::string(toString(tileProcessingStrategy))
                                         + " supports WorkAssignment=StaticGrid only");
        }
    };

    struct PersistentLaunchSettings
    {
        TileProcessingStrategy tileProcessingStrategy = TileProcessingStrategy::None;
        StreamK::WorkAssignment workAssignment = StreamK::WorkAssignment::StaticGrid;
        StreamK::WorkAssignment effectiveWorkAssignment = StreamK::WorkAssignment::StaticGrid;
        size_t selectedGrid = 0;
        size_t totalTiles = 0;
        size_t workspaceBytes = 0;
        StreamK::ClusterSchedule clusterSchedule;
        bool clusterGridClamp = false;
        int argsVersion = 0;
        origami::reduction_t reduction = origami::reduction_t::none;
        size_t               grid      = 0;
        // The dynamic decomposition the launch runs, set on the dynamic-queue path.
        std::optional<StreamK::Dynamic::KernelArguments> dynamicSplit;
        // StreamK=5 tri-state (0=OFF default/SK3, 1=ON/SK4, 2=AUTO); see
        // hipblasLtStreamKTileSchedulingMode_t. Ignored when streamK != 5.
        int                  smCountTarget = 0; // 0 = use all device CUs; >0 engages origami heuristic when mode is OFF
    };

    // Source compatibility for consumers using the former launch type.
    using StreamKSettings = PersistentLaunchSettings;

    struct GSUSettings
    {
        size_t globalAccumulation = 0;
    };

    /**
     * Which of a launch's C and D operands go through the workspace, and whether
     * its C/D strides are the packed workspace strides.
     */
    struct WorkspaceRouting
    {
        bool useWsC      = false;
        bool useWsD      = false;
        bool useWsStride = false;
    };

    /**
     * Thrown when a launch requests uniform summation order but the resolved
     * kernel configuration is not row-uniform. A distinct type so the rocblaslt
     * host layer can map it to rocblaslt_status_invalid_value; a generic
     * exception would be swallowed and reported as an internal error.
     */
    class UniformSummationOrderError : public std::runtime_error
    {
    public:
        explicit UniformSummationOrderError(const std::string& what)
            : std::runtime_error(what)
        {
        }
    };

    /**
     * Thrown when a rocRoller Stream-K launch would run data-parallel tiles.
     * The kernel cannot execute that regime. A distinct type so the rocblaslt
     * host maps it to invalid_value; a generic runtime_error is an internal error.
     */
    class RocRollerStreamKDataParallelError : public std::runtime_error
    {
    public:
        explicit RocRollerStreamKDataParallelError(const std::string& what)
            : std::runtime_error(what)
        {
        }
    };

    /**
     * Thrown when a rocRoller Stream-K launch is asked for a batch other than 1.
     * The kernargs do not count batch. A distinct type so the host maps it to
     * invalid_value, the same as the data-parallel refusal.
     */
    class RocRollerStreamKBatchError : public std::runtime_error
    {
    public:
        explicit RocRollerStreamKBatchError(const std::string& what)
            : std::runtime_error(what)
        {
        }
    };

    /**
     * Selection-time diagnostics for uniform summation order.
     *
     * Under uniform summation order the library filters out every solution it
     * cannot prove row-uniform, so a lookup can legitimately return nothing.
     * That is visible to the caller only as "no solution found", which does not
     * say whether uniform summation order was responsible or which of its
     * clauses did the work. These two functions close that gap: the filter tags
     * each rejection with a short stable token, and the caller that observes an
     * empty result asks for the tally back.
     *
     * The tally is thread-local and covers the candidates examined since the
     * last reset, which a caller performs immediately before a lookup.
     *
     * Everything here is inert unless TENSILE_DB bit 0x400000 is set: recording
     * is a branch on a cached flag, so no counting, formatting or allocation
     * happens on a normal run. It is a dedicated bit rather than a log level so
     * that enabling it does not also switch on per-call tracing.
     */
    TENSILELITEHOST_EXPORT void uniformSummationOrderSelectionTallyReset();

    /**
     * Renders the tally as `<token>:<count>` pairs, most frequent first, joined
     * by commas; "none" when no candidate reached the filter. The count of
     * candidates that reached the filter is returned through examined, so a
     * caller can tell "uniform summation order emptied the set" from "the set
     * was already empty when the filter ran".
     */
    TENSILELITEHOST_EXPORT std::string
        uniformSummationOrderSelectionTallyReport(size_t& examined, size_t& refused);

    /**
     * Represents a single kernel or set of kernels that can perform a single
     * tensor contraction.
     *
     * Can generate `KernelInvocation` objects to solve a particular problem
     * given a set of `ContractionInputs`.
     */
    class TENSILELITEHOST_EXPORT ContractionSolution : public Solution
    {
    public:
        using Problem             = ContractionProblemGemm;
        using Inputs              = ContractionInputs;
        using GroupedInputs       = ContractionGroupedInputs;
        using WGMParamsCache
            = InsertOnceCache<std::tuple<int32_t, size_t, size_t, size_t>, Problem>;
        using StaggerUParamsCache = InsertOnceCache<std::tuple<size_t, size_t, size_t>, Problem>;

        /**
         * Indicate a solution's matching type
         */
        enum class MatchingTag
        {
            Equal, // EqualityMatching
            Range, // RangeMatching
            FreeSize, // FreeSizeMatching
            GridBased, // GridBasedMatching
            MeshBased, // MeshBasedMatching
            Prediction, // PredictionMatching
            Experimental, // ExperimentalStreamK or ExperimentalMLP
            Others, // Default
        };

        static std::string Type()
        {
            return "Contraction";
        }
        virtual std::string type() const
        {
            return Type();
        }

        virtual std::string KernelName() const
        {
            return kernelName;
        }

        virtual std::string name() const
        {
            return solutionName;
        }
        virtual std::string description() const
        {
            return kernelName;
        }

        virtual bool isFallbackForHW(Hardware const&) const;

        bool isStreamK() const
        {
            return sizeMapping.isStreamK();
        }

        /**
         * @brief Returns the string representation of the solution's matching type.
         *
         * This tag is used to identify or categorize the solution for matching purposes.
         * @return A string representing the matching type of the solution.
         */
        virtual std::string matchingTag() const;

        //! Estimates based on problem size, solution tile, and  machine hardware
        //! charz:
        struct StaticPerformanceModel
        {
            size_t memReadBytesA   = 0.0; //! Estimated memory reads A
            size_t memReadBytesB   = 0.0; //! Estimated memory reads B
            size_t memReadBytesC   = 0.0; //! Estimated memory reads C
            size_t memWriteBytesD  = 0.0; //! Estimated memory writes D
            size_t memReadBytes    = 0.0;
            size_t memGlobalReads  = 0;
            size_t memGlobalWrites = 0;
        };

        struct Granularities
        {
            double numTiles0  = 0.0; //! number of tiles in 0 dimension
            double numTiles1  = 0.0; //! number of tiles in 1 dimension
            double totalTiles = 0.0;
            double tilesPerCu = 0.0;

            //! Granularity is measured 0..1 with 1.0 meaning no granularity loss
            double tile0Granularity          = 0.0; // loss due to tile0
            double tile1Granularity          = 0.0;
            double cuGranularity             = 0.0;
            double waveGranularity           = 0.0;
            double totalGranularity          = 0.0;
            double totalTileAwareGranularity = 0.0;
            double natCuGranularity          = 0.0;
            double natTilesPerCu             = 0.0;
            double suTilesPerCu              = 0.0;
            double suCuGranularity           = 0.0;
            double waves                     = 0.0;
            double suWavesPerSimdx2          = 0.0;
            double suWaveGranularity         = 0.0;

            int CUs = 0;

            double MT0;
            double MT1;
            double GSU;
            double LSU;
        };

        struct ProjectedPerformance
        {
            Granularities granularities;

            double speedGFlops = 0.0; //! final gflops projection
            int    CUs         = 0;

            StaticPerformanceModel staticModel;
        };

        // Result of host-side AdaptiveGemmNTAB dispatch.
        // nta/ntb are either 0 (cached) or 4 (non-temporal).
        // Packed into internalArg0 bits 12/13 when InternalArgsSupport.version >= 3.
        struct AdaptiveGemmNTAB
        {
            uint32_t nta = 0;
            uint32_t ntb = 0;
        };

        bool checkInternalArgumentsSupport(ContractionProblem const& problem,
                                           std::ostream&             stream,
                                           bool                      debug = false) const;

        /**
         * Calculate required workspace size.
         */
        size_t requiredWorkspaceSize(Problem const& problem, Hardware const& hardware) const;
        size_t requiredWorkspaceSizeGsu(Problem const&  problem,
                                        Hardware const& hardware,
                                        size_t          gsu) const;
        size_t requiredWorkspaceSizeGroupedGemm(std::vector<Problem> const& problems,
                                                Hardware const&             hardware) const;
        size_t requiredHostSizeGroupedGemmSingle(Problem const&  problem,
                                                 Hardware const& hardware) const;

        // Publishes the host argument bytes for one grouped-GEMM problem of this
        // solution. The first stored value is kept.
        void ensureRequiredHostWorkspaceSize(Problem const& problem, Hardware const& hardware)
        {
            if(requiredHostWorkspaceSizePerProblem.load(std::memory_order_acquire)
               != static_cast<size_t>(-1))
                return;
            size_t expected = static_cast<size_t>(-1);
            size_t computed = requiredHostSizeGroupedGemmSingle(problem, hardware);
            requiredHostWorkspaceSizePerProblem.compare_exchange_strong(
                expected, computed, std::memory_order_release, std::memory_order_relaxed);
        }

        size_t requiredSynchronizerSize(Problem const& problem, Hardware const& hardware) const;

        void                 calculateTiles(dim3& tiles,
                                            ContractionSolution::Problem const& problem) const;
        size_t               customTilesK(ContractionSolution::Problem const& problem) const;
        void                 calculateGrid(dim3&                               workGroupSize,
                                           dim3&                               numWorkGroups,
                                           ContractionSolution::Problem const& problem) const;
        // Workgroup grid that generateSingleCall hands to the cluster launch of a
        // non-persistent kernel with clusterDim > 1. Not meaningful otherwise.
        dim3                 clusterLaunchGrid(Problem const& problem, Hardware const& hardware) const;
        // False when a non-persistent cluster launch of this problem would hold
        // more than KernelInvocation::MaxClusterGridDimYZ clusters in y or z.
        // Always true for other kernels.
        bool                 clusterLaunchGridFits(Problem const&  problem,
                                                   Hardware const& hardware) const;
        origami::reduction_t getSKReduction(Problem const& problem, Hardware const& hardware) const;
        // A handwritten kernel that also completes parallel reduction (the only
        // case the flag matters for) and has no per-tile extra iterations, so
        // its uniform-summation-order tree split needs F | itersPerTile; see
        // origami::config_t::tree_split_needs_divisor.
        bool                 customTreeSplitNeedsDivisor() const;
        size_t               getSKGrid(Problem const&       problem,
                                       Hardware const&      hardware,
                                       size_t               tiles,
                                       origami::reduction_t reductionStrat) const;
        // Resolve the effective StreamK=5 hybrid sub-mode for a launch: returns
        // true for the dynamic (SK4) path, false for the static (SK3) path.
        // Precedence (highest first): the TENSILE_STREAMK5_FORCE_MODE debug env
        // override (0=force static, 1=force dynamic), then the problem tri-state
        // streamKTileSchedulingMode (0=OFF/static unless smCountTarget()>0,
        // 1=ON/dynamic), then AUTO (2) via the origami hybrid-mode heuristic.
        // Only meaningful when
        // sizeMapping.hasHybridAssignment(). This is the single source of truth shared by
        // grid sizing (getSKGrid) and kernel-arg packing (generateSingleCall) so
        // the launch grid and the packed args can never disagree.
        bool                 streamK5EffectiveDynamic(Problem const&  problem,
                                                      Hardware const& hardware) const;
        // Selection-time predicate for the StreamK dynamic-queue / work-stealing
        // path. The SK4 and dynamic sub-path of SK5 kernels hardcode a
        // power-of-two per-XCD queue count and mask indices with (Q-1); that fast
        // masking is only valid when the device exposes a power-of-two number of
        // XCDs. Returns false (and warns once) when this solution would take the
        // dynamic-queue path but the hardware's NUM_XCD is not a power of two
        // (e.g. MI300A = 6), so the solution is EXCLUDED from selection rather
        // than silently degraded to tree reduction. All other solutions return
        // true. Wired into softwarePredicate() (SolutionLibrary.hpp) and the
        // client's explicit all-solutions iterator, which otherwise bypasses
        // library selection.
        bool                 streamKDynamicQueueSupported(Problem const&  problem,
                                                          Hardware const& hardware) const;
        // Selection-time filter for uniform summation order. Resolves StreamK /
        // GSU / StaggerU the same way solve() does and admits only launches
        // checkUniformSummationOrder() would accept, except the StreamK
        // Synchronizer pointer (not allocated yet). Wired into softwarePredicate().
        bool                 uniformSummationOrderSupported(Problem const&  problem,
                                                            Hardware const& hardware) const;
        // Device scalar alpha reuses the ScaleAlphaVec pointer and reserves
        // internalArg0 bit 11. Reject older kernels which do not advertise the
        // matching load and GSU-mask layout.
        bool                 deviceScalarAlphaSupported(Problem const& problem) const;
        bool                 deviceScalarAlphaSupported(std::vector<Problem> const& problems) const;
        size_t               partialTileSize(size_t skGrid) const;
        // Threads in one workgroup of the kernel.
        size_t threadsPerWorkGroup() const;
        // StreamK::Dynamic::computeSplit() for this solution, problem and hardware.
        // Every consumer of the dynamic decomposition calls it, so they agree.
        // Handwritten kernels (handwrittenCustomKernel()) keep every tile whole.
        StreamK::Dynamic::KernelArguments streamKDynamicDecomposition(Problem const&  problem,
                                                                      Hardware const& hardware,
                                                                      size_t          tiles) const;

        // Compute the StreamK launch-parameter DECISIONS for this solution on the
        // given problem/hardware. solve() does NOT consume this on the hot path:
        // it builds StreamKSettings from resolveStreamKSettings() and derives the
        // dynamic-queue predicate inline, and calls this only under
        // Debug::printStreamKLaunchSummary(). Both paths run the same reduction /
        // grid / workspace-DP-fallback helpers, so the decisions reported here
        // are the launch values; keeping them in step is a maintenance
        // obligation, not a structural guarantee. Also directly callable from
        // unit tests. Existing helpers are reused where
        // possible (streamK5EffectiveDynamic, getSKReduction, getSKGridImpl,
        // partialTileSize); the makeArgs packing quantities are re-derived. Each
        // Decisions field documents its own provenance (available vs
        // recomputed). Has no effect on the launch beyond producing these values, and
        // never mutates solution or problem state. For a non-StreamK solution
        // (!sizeMapping.isStreamK()) it returns immediately with a default-initialised
        // snapshot resolved from sizeMapping's execution policy.
        PersistentLaunchSettings resolvePersistentSettings(Problem const& problem,
                                                           Hardware const& hardware) const;

        // Constant-time policy/version guards used during dispatch.
        void validatePersistentLoopArgsVersion() const;
        // Validate the complete descriptor when loading a solution. Programmatic
        // callers must also validate after constructing or changing a descriptor.
        void validatePersistentLoopArgs() const;
        // Reduction modes and post kernels of the custom kernel descriptor.
        void validateCustomPostKernels() const;

        // Prebuilt kernels retain their declared scheduling ABI even when their
        // cluster geometry also supports the spatial schedule. Policy and shape
        // compatibility are checked by validatePersistentLoopArgs().
        bool usesStreamKSpatialCluster() const
        {
            return internalArgsSupport.persistentLoopArgsVersion == 2;
        }

        // Whether this launch packs skTiles = 0 because uniform summation order
        // keeps a static two-tile StreamK grid below the tile count (see
        // StreamK::Static::uniformOrderDataParallel). The grid snap, kernel-arg
        // packers, workspace sizing, flag-region clamp and uniform-summation-order
        // gate all call this on the final grid so they agree the launch is
        // all data-parallel. effectiveDynamicHint is the resolved static or
        // dynamic arm of a hybrid WorkAssignment when the caller has one; null
        // resolves it only if needed.
        // Spatial-cluster StreamK and handwritten custom kernels keep their own
        // splits and always return false.
        bool streamKUniformOrderDataParallel(Problem const&  problem,
                                             Hardware const& hardware,
                                             size_t          tiles,
                                             size_t          grid,
                                             bool const*     effectiveDynamicHint) const;

        void printPersistentLaunchSummary(std::ostream& os, Problem const& problem,
                                          PersistentLaunchSettings const& launch) const;

        StreamK::Decisions computeStreamKDecisions(Problem const&  problem,
                                                   Hardware const& hardware) const;

        // Print a one-line StreamK launch summary of the given decisions. Called
        // from solve() only when Debug::printStreamKLaunchSummary() is set;
        // exposed for tests.
        void printStreamKLaunchSummary(std::ostream&              os,
                                       Problem const&             problem,
                                       StreamK::Decisions const&  decisions) const;

        static float computeGranularity(float x);

        Granularities computeGranularities(Hardware const& hardware,
                                           double          M,
                                           double          N,
                                           double          K,
                                           double          NumBatches,
                                           uint32_t        autoGsuVal) const;

        StaticPerformanceModel staticPerformanceModel(double M,
                                                      double N,
                                                      double K,
                                                      double NumBatches,
                                                      double MT0,
                                                      double MT1,
                                                      double NumCUs,
                                                      double totalGranularity,
                                                      int    globalSplitU) const;

        /**
         * Calculate the projected performance based on granularity loss.
         */
        ProjectedPerformance projectedPerformance(Problem const&  problem,
                                                  Hardware const& hardware) const;

        /**
         * Generate a set of kernel calls to solve a particular problem.
         */
        virtual std::vector<KernelInvocation> solve(ContractionProblem const& problem,
                                                    ProblemInputs const&      inputs,
                                                    Hardware const&           hardware,
                                                    void*                     hipHostMemory,
                                                    size_t                    hipHostMemorySize,
                                                    hipStream_t               stream) const;

        virtual std::vector<KernelInvocation>
            solve(Problem const& problem, Inputs const& inputs, Hardware const& hardware) const;

        virtual std::vector<KernelInvocation> solveGroupedGemm(std::vector<Problem> const& problems,
                                                               GroupedInputs const&        inputs,
                                                               Hardware const&             hardware,
                                                               void*       hipHostMemory,
                                                               size_t      hipHostMemorySize,
                                                               hipStream_t stream) const;

        // The problems and inputs are passed by device memory
        virtual std::vector<KernelInvocation>
            solveGroupedGemmGPU(std::vector<Problem> const& problems,
                                GroupedInputs const&        inputs,
                                Hardware const&             hardware,
                                const void*                 dUA,
                                const void*                 workspace,
                                hipStream_t                 stream) const;

        // For Tensile debugging, will allocate and initialize DeviceUserArguments with the problems and inputs.
        virtual std::vector<KernelInvocation> solveTensileGPU(ContractionProblem const& problem,
                                                              ProblemInputs const&      inputs,
                                                              Hardware const&           hardware,
                                                              void**                    dUA,
                                                              void**                    dUAHost,
                                                              void*       hipHostMemory,
                                                              size_t      hipHostMemorySize,
                                                              hipStream_t stream) const;

        // For Tensile debugging, will allocate and initialize DeviceUserArguments with the problems and inputs.
        virtual std::vector<KernelInvocation>
            solveTensileGroupedGemmGPU(std::vector<Problem> const& problems,
                                       GroupedInputs const&        inputs,
                                       Hardware const&             hardware,
                                       void**                      dUA,
                                       void**                      dUAHost,
                                       void*                       hipHostMemory,
                                       size_t                      hipHostMemorySize,
                                       hipStream_t                 stream) const;

        virtual void relaseDeviceUserArgs(void* dUA, void* dUAHost);

        /**
         * resolvedGlobalAccumulation is the mode the kernel will actually run in.
         * AdaptiveGemmGSUA lets getAccumulation() pick it per launch, so it can
         * differ from sizeMapping.globalAccumulation; the argument layout has to
         * follow the resolved mode, not the compiled-in one.
         */
        template <bool T_Debug, bool insertKernelArgs, typename KA>
        void singleCallArgs(Problem const&           problem,
                            ContractionInputs const& inputs,
                            uint32_t const&          workspaceOffsetInByte,
                            Hardware const*          hardware,
                            dim3 const&              problemNumGroupTiles,
                            dim3 const&              numWorkGroups,
                            KA&                      args,
                            PersistentLaunchSettings const&   launch,
                            size_t                   resolvedGlobalAccumulation) const;

        // calculateInternalArgs() shifts the stagger group (StaggerU in bits [7:0], the stride
        // shift in [12:8], the mapping in [15:13]) into internalArg0 bits [31:16], so StaggerU is
        // internalArg0 bits [23:16]. The kernel decodes the same bits in
        // tensilelite/tensilelite/KernelWriterAssembly.py.
        static constexpr uint32_t kInternalArg0StaggerUShift = 16;
        static constexpr uint32_t kInternalArg0StaggerUMask  = 0xFF;

        template <bool T_Debug>
        void calculateInternalArgs(uint32_t&                           internalArg0,
                                   uint32_t&                           internalArg1,
                                   Hardware const*                     hardware,
                                   const ContractionProblemParameters& param,
                                   int32_t                             autoWGM,
                                   size_t                              autoWGMXCC,
                                   size_t                              autoWGMXCCCHUNK,
                                   size_t                              autoWGMXCCSPLITK,
                                   size_t                              autoStaggerUMapping,
                                   size_t                              autoStaggerU,
                                   size_t                              autoStaggerUStrideShift,
                                   uint32_t                            autoGsuVal,
                                   AdaptiveGemmNTAB                    ntab) const;

        // Bit of the gemm_count arg (ArgType is bits 30-31) set for a single call that is a
        // pure gemm, see pureGemmCall. Only grouped gemm reads the count.
        static constexpr uint32_t PureGemmArgBit = 1u << 29;

        // True when the kernel's pure-gemm store pass gives this call's result: beta == 0,
        // null bias and scaleAlphaVec, activation none. Mirrors the kernel's epilogue test
        // (KernelWriterAssembly.pureGemmEpilogueFlag); false unless the solution has the
        // pureGemmArgBit capability.
        bool pureGemmCall(Problem const& problem, ContractionInputs const& inputs) const;

        // Common kernel related arguments (e.g. gemm_count, arg type, MT, GSU...)
        template <bool T_Debug, bool Legacy, typename KA>
        void kernelArgs(uint32_t                            gemmCount,
                        uint32_t                            argType,
                        KA&                                 args,
                        uint32_t                            numWorkGroups,
                        Hardware const*                     hardware,
                        const ContractionProblemParameters& param,
                        int32_t                             autoWGM,
                        size_t                              autoWGMXCC,
                        size_t                              autoWGMXCCCHUNK,
                        size_t                              autoWGMXCCSPLITK,
                        size_t                              autoStaggerUMapping,
                        size_t                              autoStaggerU,
                        size_t                              autoStaggerUStrideShift,
                        uint32_t                            autoGsuVal,
                        AdaptiveGemmNTAB                    ntab) const;

        template <typename KA>
        inline void calculateSingleCallWorkGroupItems(std::vector<Problem> const& problems,
                                                      const TensileLite::dim3&    workGroupSize,
                                                      TensileLite::dim3&          numWorkGroups,
                                                      TensileLite::dim3&          numWorkItems,
                                                      KA&                         h_args,
                                                      uint32_t                    gsu) const;

        // Launch values shared by a custom kernel and its post kernels.
        struct CustomCallSchedule
        {
            int      computeUnits         = 1;
            dim3     tiles                = {0, 0, 0};
            uint32_t autoGsuVal           = 0;
            uint32_t gsu                  = 0;
            size_t   resolvedAccumulation = 0;
            // Set only when usesRocRollerStreamK().
            std::optional<uint32_t> rocRollerGrid;
        };

        CustomCallSchedule customCallSchedule(Problem const&     problem,
                                              Hardware const&    hardware,
                                              GSUSettings const& gsuSettings) const;

        // Sets the workgroup size and count of a custom or post kernel launch.
        // bands is the post kernel's TilesBands factor; the main kernel passes 0,
        // which rejects a TilesBands grid.
        void customCallGrid(KernelInvocation&                       rv,
                            dim3 const&                             threads,
                            vector3<CustomGridSize> const&          grid,
                            size_t                                  bands,
                            std::vector<CustomArgDefinition> const& args,
                            Problem const&                          problem,
                            CustomCallSchedule const&               schedule,
                            PersistentLaunchSettings const&         launch) const;

        // Appends args to rv.args; reads rv.numWorkGroups, so call customCallGrid first.
        template <bool T_Debug>
        void packCustomArgs(KernelInvocation&                       rv,
                            std::vector<CustomArgDefinition> const& args,
                            Problem const&                          problem,
                            ContractionInputs const&                inputs,
                            Hardware const&                         hardware,
                            PersistentLaunchSettings const&         launch,
                            CustomCallSchedule const&               schedule) const;

        // Under parallel reduction, postCalls (when given) receives one call per
        // post kernel, packed from the main kernel's schedule and launch.
        template <bool T_Debug>
        KernelInvocation generateCustomCall(Problem const&                  problem,
                                            ContractionInputs const&        inputs,
                                            Hardware const&                 hardware,
                                            PersistentLaunchSettings const& launch,
                                            GSUSettings const&              gsuSettings,
                                            std::vector<KernelInvocation>*  postCalls
                                            = nullptr) const;

        // Temporary: the proven per-feature argument-packing path, restored from
        // develop and used for all Tensile-generated kernels while the generic
        // generateCustomCall path is validated for newer features (subtile,
        // gfx950, StreamK work-stealing). Handwritten/external custom kernels
        // still go through generateCustomCall. See gating in solve().
        template <bool T_Debug>
        KernelInvocation generateSingleCall(Problem const&           problem,
                                            ContractionInputs const& inputs,
                                            Hardware const&          hardware,
                                            PersistentLaunchSettings const&   launch,
                                            GSUSettings const&       gsuSettings) const;

        template <bool T_Debug, typename KA>
        KernelInvocation generateSingleCallGroupedGemm(std::vector<Problem> const& problems,
                                                       GroupedInputs const&        inputs,
                                                       Hardware const&             hardware,
                                                       KA&                         h_args,
                                                       void const* userArgs = nullptr) const;

        template <bool T_Debug>
        KernelInvocation generateBetaOnlyCall(Problem const&           problem,
                                              ContractionInputs const& inputs) const;

        template <bool T_Debug>
        KernelInvocation generateBetaOnlyCallGroupedGemm(std::vector<Problem> const& problems,
                                                         GroupedInputs const&        inputs) const;

        std::string betaOnlyKernelName(Problem const& problem) const;

        template <bool T_Debug, typename KA>
        void outputConversionCallArgs(Problem const&           problem,
                                      ContractionInputs const& inputs,
                                      uint32_t const&          workspaceOffsetInByte,
                                      KA&                      args,
                                      PersistentLaunchSettings const&   launch,
                                      uint32_t                 autoGsuVal,
                                      size_t                   resolvedGlobalAccumulation,
                                      uint32_t                 additionalPaddingPerBatchGeneralBatch=0) const;

        template <typename KA>
        inline void calculateConversionCallWorkGroupItems(
            std::vector<ContractionSolution::Problem> const& problems,
            size_t&                                          vw,
            const TensileLite::dim3&                         workGroupSize,
            TensileLite::dim3&                               numWorkGroups,
            TensileLite::dim3&                               numWorkItems,
            KA&                                              args) const;

        template <bool T_Debug>
        KernelInvocation generateOutputConversionCall(Problem const&           problem,
                                                      ContractionInputs const& inputs,
                                                      PersistentLaunchSettings const&   launch,
                                                      uint32_t                 autoGsuVal,
                                                      size_t resolvedGlobalAccumulation) const;

        template <bool T_Debug, typename KA>
        KernelInvocation
            generateOutputConversionCallGroupedGemm(std::vector<Problem> const& problems,
                                                    GroupedInputs const&        inputs,
                                                    Hardware const&             hardware,
                                                    KA&                         h_args) const;

        template <bool T_Debug>
        KernelInvocation updateUserArgsOutputConversionCallGroupedGemm(
            std::vector<ContractionSolution::Problem> const& problems,
            const void*                                      userArgs,
            const void*                                      workspace) const;

        std::string outputConversionKernelName(Problem const&           problem,
                                               ContractionInputs const& inputs,
                                               size_t                   vw,
                                               size_t                   gsu) const;

        template <bool T_Debug>
        KernelInvocation generateReductionCall(Problem const&           problem,
                                               ContractionInputs const& inputs) const;

        KernelInvocation generateCommWaitCall(Problem const&           problem,
                                              ContractionInputs const& inputs) const;

        std::string outputReductionKernelName(Problem const&           problem,
                                              ContractionInputs const& inputs,
                                              size_t                   mt0,
                                              size_t                   mt1,
                                              size_t                   vw) const;

        struct InternalArgsSupport
        {
            int  version            = 0;
            int  persistentLoopArgsVersion = 0;
            bool gsu                = true;
            bool wgm                = true;
            bool staggerU           = true;
            // Kernel distributes Stream-K extra iters within each tile when
            // skGrid % skTiles == 0. Older/custom kernels leave this false;
            // newly generated StreamK 3 / SK5 set it true. Uniform-summation-order
            // grid steering consults the same bit.
            bool perTileExtraIters  = false;
            // SupportStreamKArrivalFixup (GlobalParameters.py): dynamic tiles
            // are split only for these. Older/custom kernels leave this false.
            bool arrivalFixup = false;
            // SupportStreamKDynamicUnevenParts: the dynamic path decodes split
            // parts of unequal length (StreamK::Dynamic::partIterRange()), so
            // tiles split into exactly the parts asked for. Older/custom kernels
            // decode equal parts and leave this false.
            bool dynamicUnevenParts = false;
            // SupportStreamKDynamicParallel (GlobalParameters.py): the parallel
            // bit is set only for these. Older/custom kernels leave this false.
            bool dynamicParallel = false;
            // Kernel takes the ProbeAddr/ProbeEpoch/ProbeGrid tail args (CU-occupancy probe).
            bool occupancyProbe     = false;
            // Kernel reads bit 29 of the gemm_count arg (PureGemmArgBit) as "pure gemm call".
            bool pureGemmArgBit     = false;
            // Grouped kernel can read the native argument block instead of packed records.
            bool groupedNativeArgs  = false;
            bool useUniversalArgs   = true;
            bool useSFC             = false;
        };

        struct ProblemType
        {
            std::string      operationIdentifier;
            bool             transA                    = false;
            bool             transB                    = false;
            rocisa::DataType aType                     = rocisa::DataType::Float;
            rocisa::DataType bType                     = rocisa::DataType::Float;
            rocisa::DataType cType                     = rocisa::DataType::Float;
            rocisa::DataType dType                     = rocisa::DataType::Float;
            rocisa::DataType eType                     = rocisa::DataType::Float;
            rocisa::DataType computeInputTypeA         = rocisa::DataType::Float;
            rocisa::DataType computeInputTypeB         = rocisa::DataType::Float;
            rocisa::DataType computeType               = rocisa::DataType::Float;
            rocisa::DataType f32XdlMathOp              = rocisa::DataType::Float;
            rocisa::DataType activationComputeDataType = rocisa::DataType::Float;
            bool             highPrecisionAccumulate   = false;
            bool             useBeta                   = true;
            bool             useGradient               = false;
            int              useBias                   = 0;
            bool             useE                      = false;
            bool             useGateResidual           = false;
            std::string      useScaleAB                = "";
            bool             useScaleCD                = false;
            int              useScaleAlphaVec          = 0;
            bool             useInitialStridesAB       = false;
            bool             useInitialStridesCD       = false;
            bool             stridedBatched            = true;
            bool             outputAmaxD               = false;
            bool             outputPeerD               = false;
            bool             groupedGemm               = false;
            ActivationType   activationType            = ActivationType::None;
            int              activationArgLength       = 0;
            bool             activationNoGuard         = false;

            std::vector<int>              biasSrcWhiteList;
            std::vector<rocisa::DataType> biasDataTypeWhiteList;
            std::vector<rocisa::DataType> gateResidualDataTypeWhiteList;

            int  sparse                     = 0;
            bool stochasticRounding         = false;
            bool supportDeviceUserArguments = false;
            bool swizzleTensorA             = false;
            bool swizzleTensorB             = false;
            FusedA2A fusedA2A                   = FusedA2A::Disabled;
            int  metadataLayout             = 0;
            // w4a16 group size, zero-point and encoding come from predicates and the problem;
            // a runtime-group kernel matches several group sizes.
            int  mxBlockA                   = 0;
            int  mxBlockB                   = 0;
            // Free-dimension extent of the MX scaling tile (M for A, N for B).
            // 1 == the original 1xmxBlock layout; absent from older logic files,
            // where mapOptional leaves it at 1.
            int  mxBlockFreeA               = 1;
            int  mxBlockFreeB               = 1;
            rocisa::DataType mxTypeA        = rocisa::DataType::E8;
            rocisa::DataType mxTypeB        = rocisa::DataType::E8;

            // In-device MX scale layout expected by the kernel: a MXScaleFormat
            // value, stored as an int so it round-trips through msgpack and YAML
            // logic files without an explicit enum schema. Mirrors the
            // MXScaleFormat solution parameter (see tensilelite/Common/ValidParameters.py).
            // The host (DataInitialization) consults this to decide whether to
            // apply the K-dimension swizzle on the MX scale tensor before upload.
            int mxScaleFormat = static_cast<int>(MXScaleFormat::NoSwizzle);
        };

        struct LinearModel
        {
            double slope     = 1.0;
            double intercept = 0.0;
            double max       = 1000.0;
        };

        int                          index       = 0;
        uint64_t                     solutionUid = 0;
        std::string                  kernelName;
        std::string                  solutionName;
        ThreadSafeValue<std::string> codeObjectFilename;
        bool                         debugKernel     = false;
        bool                         kernelArgsLog   = false;
        mutable int                  isFallbackCUSol = -1; // -1:unset, 0:false, 1:true
        mutable WGMParamsCache       wgmParamsCache
            = WGMParamsCache(std::make_tuple(INT32_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX));
        mutable StaggerUParamsCache staggerUParamsCache
            = StaggerUParamsCache(std::make_tuple(SIZE_MAX, SIZE_MAX, SIZE_MAX));

        std::shared_ptr<Predicates::Predicate<Task>> taskPredicate
            = std::make_shared<Predicates::True<Task>>();
        std::shared_ptr<Predicates::Predicate<Problem>> problemPredicate
            = std::make_shared<Predicates::True<Problem>>();
        std::shared_ptr<Predicates::Predicate<Hardware>> hardwarePredicate
            = std::make_shared<Predicates::True<Hardware>>();

        SizeMapping  sizeMapping;
        CustomKernel customKernel;

        InternalArgsSupport internalArgsSupport;

        ProblemType problemType;

        // Host argument bytes for one grouped-GEMM problem of this solution.
        // ensureRequiredHostWorkspaceSize publishes the first value and keeps it.
        std::atomic<size_t> requiredHostWorkspaceSizePerProblem{static_cast<size_t>(-1)};

        /// Debugging purposes.  Shouldn't contain any vital information that isn't
        /// somewhere else.
        int32_t               libraryLogicIndex = -1;
        std::map<int, double> ideals;
        LinearModel           linearModel;
        MatchingTag           tag{MatchingTag::Others};

        /**
         * Unroll iterations spanned by one indivisible unit of K.
         *
         * Normally one: a workgroup may be handed any K range. Under the
         * host-preswizzled MX scale layout the scale period is a fixed 256 K
         * whatever the data type, so a DepthU below that makes one scale fetch
         * serve 256/DepthU consecutive iterations. The kernel picks the phase
         * within that group from a compile-time constant and the swizzle block
         * is atomic, so a range that begins partway through one is unaddressable
         * and silently applies the wrong scales. Stream-K divides K in these
         * units; see the matching skKGranularity() in Components/StreamK.py.
         */
        size_t skKGranularity() const
        {
            constexpr size_t scaleSwizzleK = 256;
            if(problemType.mxScaleFormat != static_cast<int>(MXScaleFormat::HostPreSwizzle)
               || sizeMapping.depthU == 0 || sizeMapping.depthU >= scaleSwizzleK
               || scaleSwizzleK % sizeMapping.depthU != 0)
                return 1;
            return scaleSwizzleK / sizeMapping.depthU;
        }

        std::tuple<int32_t, size_t, size_t, size_t> calculateAutoWGM(Problem const&  problem,
                                                                     Hardware const* hardware,
                                                                     uint32_t        skgrid) const;
        std::tuple<size_t, size_t, size_t>  calculateAutoStaggerU(Problem const&  problem,
                                                                  Hardware const* hardware,
                                                                  uint32_t        skgrid,
                                                                  int32_t         autoWGM) const;
        // The one StaggerU a grouped launch packs. A group with any problem under
        // uniform summation order packs StaggerU off.
        std::tuple<size_t, size_t, size_t>
            calculateGroupedAutoStaggerU(std::vector<Problem> const& problems,
                                         Hardware const*             hardware,
                                         int32_t                     autoWGM) const;
        uint32_t calculateAutoGSU(Problem const& problem, Hardware const* hardware) const;

        double calculateDimensionM(Problem const&  problem) const;
        double calculateDimensionN(Problem const&  problem) const;
        double calculateNumBatches(Problem const&  problem) const;
        SizeMapping getSizeMapping(void) const {return sizeMapping;};
        origami::data_type_t getOrigamiDatatype(Problem const&  problem) const;
        AdaptiveGemmNTAB calculateAdaptiveGemmNTAB(Problem const&  problem,
                                                   Hardware const* hardware) const;

        // True for an externally captured kernel (rocRoller, aiter, triton) as
        // opposed to a Tensile-generated one that merely carries customKernel
        // metadata. Public because hipBLASLt's dispatch layer needs it to tell
        // the two apart when sizeMapping alone cannot (tensile_host.cpp).
        bool handwrittenCustomKernel() const;

        // True for a hand-written custom kernel launched on rocRoller's Stream-K
        // grid: one whose grid or workspace is RocRollerStreamK, or that reads
        // an RR_SK kernarg derived from that grid.
        bool usesRocRollerStreamK() const;

        // True when this solution is a rocRoller Stream-K kernel and the launch
        // for problem would run data-parallel tiles, which the kernel cannot do
        // (see rocRollerStreamKHasDataParallelTiles in RocRollerStreamKKernargs.hpp).
        // The launch throws in that case; selection must refuse the solution.
        //
        // The grid origami picks depends on problem.workspaceSize(): a workspace
        // too small for the partial tiles forces the grid to the tile count.
        // A support check with a small workspace can therefore report no
        // data-parallel tiles, and a later launch of the same problem with a
        // larger workspace can throw. The check fails safe. It is not a
        // function of the problem sizes alone.
        bool rocRollerStreamKHasDataParallelTiles(Problem const&  problem,
                                                  Hardware const& hardware) const;

    private:
        WorkspaceRouting workspaceRouting(size_t                          resolvedAccumulation,
                                          size_t                          gsu,
                                          PersistentLaunchSettings const& launch) const;

        void validateStreamKClusterDescriptor() const;

        [[nodiscard]] StreamK::ArgumentSlots
            calculateStreamKArgs(StreamK::WorkAssignment mode,
                                 Hardware const&         hardware,
                                 Problem const&          problem,
                                 StreamKSettings const&  launch,
                                 dim3 const&             tiles,
                                 uint32_t                itersPerTile) const;

        // A descriptor's StreamK words all belong to one family, fixed by the first
        // semantic that packs them. Packs them if `cache` is empty; otherwise throws if
        // `mode` is not the family already cached.
        StreamK::ArgumentCache const& getStreamKArgs(std::optional<StreamK::ArgumentCache>& cache,
                                                     StreamK::WorkAssignment                mode,
                                                     Hardware const&                        hardware,
                                                     Problem const&                         problem,
                                                     StreamKSettings const&                 launch,
                                                     dim3 const&                            tiles) const;

        template <StreamK::WorkAssignment Mode>
        auto const& getStreamKArgsHelper(std::optional<StreamK::ArgumentCache>& cache,
                                         Hardware const&                        hardware,
                                         Problem const&                         problem,
                                         StreamKSettings const&                 launch,
                                         dim3 const&                            tiles) const
        {
            if constexpr(Mode == StreamK::WorkAssignment::StaticGrid)
            {
                static StreamK::Static::KernelArguments const zero{};
                // Asked first so a launch without a grid still fixes and checks the family.
                auto const& args = getStreamKArgs(cache, Mode, hardware, problem, launch, tiles);
                if(launch.grid == 0)
                    return zero;
                return std::get<StreamK::Static::KernelArguments>(args.slots.words);
            }
            else if constexpr(Mode == StreamK::WorkAssignment::DynamicWorkQueue)
            {
                return std::get<StreamK::Dynamic::KernelArguments>(
                    getStreamKArgs(cache, Mode, hardware, problem, launch, tiles).slots.words);
            }
            else if constexpr(Mode == StreamK::WorkAssignment::Hybrid)
            {
                // Hybrid picks its sub-mode per launch; the words are whichever it resolved to.
                return getStreamKArgs(cache, Mode, hardware, problem, launch, tiles).slots.words;
            }
            else
            {
                static_assert(Mode != Mode, "Unknown StreamK work assignment");
            }
        }

        // tiles is the total number of partial tiles, including batches and
        // splits. The caller supplies it using either GSU tiles or a StreamK grid.
        // Preserve the auxiliary-workspace rules even when gsu is zero or one.
        size_t requiredWorkspaceSizeForSplitTiles(Problem const& problem,
                                                 size_t         gsu,
                                                 size_t         tiles) const;

        bool customKernelReduces(CustomReductionMode mode) const;
        // A handwritten kernel without tree support launches data parallel
        // whenever the resolved reduction is not parallel.
        bool customDataParallelClamp(origami::reduction_t reduction) const;
        // A handwritten parallel launch is exactly F workgroups per tile, each
        // with at least one K unit; otherwise it demotes to tree.
        void snapCustomParallelGrid(origami::reduction_t& reduction,
                                    size_t&               grid,
                                    size_t                tiles,
                                    size_t                itersPerTile) const;

        // The Stream-K grid for a rocRoller custom kernel: the single source of
        // truth for both the launch geometry and the numWGs kernarg, which must
        // never disagree, and for the partial-tile workspace sized from it.
        //
        // Deliberately NOT getPersistentGridImpl() / resolveStreamKSettings():
        // rocRoller partitions work differently and substituting Tensile's
        // decomposition would silently corrupt its fixup pass.
        //
        // A port of rocRoller's chooseStreamKGridSize
        // (library/src/amd_detail/rocblaslt/src/rocroller/runtime_args_selection.cpp):
        // origami::streamk::select_reduction then select_grid_size, both in
        // k_split_aware mode, over the same field set rocRoller populates. The
        // marshalling lives in RocRollerStreamKGrid.hpp so the oracle test
        // (tests/RocRollerStreamKGrid_test.cpp) can hold it against a verbatim
        // transcription of that function.
        //
        // Deliberately NOT getPersistentGridImpl()'s origami adapter: that one
        // also sets a_transpose, b_transpose, mi and workgroup_mapping and uses
        // depthU for mt.k, which selects a different grid.
        //
        // One deviation, documented at the definition: customKernel.occupancy
        // == 0 (not recorded by the logic file) means the grid cannot be
        // reproduced at all, so this falls back to the CU count honouring
        // smCountTarget and persistentMaxCUs, clamped to StreamKFlagElements.
        // So does missing analytical hardware, and an empty problem (M, N or
        // batch 0), on which origami divides by the zero tile count.
        // chooseStreamKGridSize returns the origami answer unchanged. The
        // launch keeps that answer when no workgroup holds a partial tile
        // (tiles % grid == 0), which is a data-parallel grid of one workgroup
        // per tile and may exceed StreamKFlagElements. A grid that does write
        // flags (tiles % grid != 0) and is wider than that slot is clamped to
        // it: each problem's flag slot is StreamKFlagElements ints.
        // Defined in StreamK.cpp, next to the other Stream-K launch helpers.
        uint32_t rocRollerStreamKGrid(Problem const& problem, Hardware const& hardware) const;

        // The grid a launch uses, or a throw when that grid would run
        // data-parallel tiles. Memoised by the caller.
        uint32_t rocRollerStreamKCheckedGrid(Problem const&  problem,
                                             Hardware const& hardware) const;

        // Same StreamK grid / reduction solve() packs, including the
        // insufficient-workspace fall back to tree + grid==tiles.
        //
        // effectiveDynamicHint, when non-null, is the SK5 sub-mode the caller
        // already resolved for this (problem, hardware); it avoids a second
        // streamK5EffectiveDynamic() call, which can run the origami hybrid-mode
        // heuristic. Null recomputes.
        StreamKSettings resolveClusteredStreamKSettings(Problem const& problem,
                                                         Hardware const& hardware) const;

        StreamKSettings resolveStreamKSettings(Problem const&  problem,
                                               Hardware const& hardware,
                                               bool const* effectiveDynamicHint = nullptr) const;

        // streamKDynamicDecomposition() on the dynamic-queue path, else all tiles
        // whole. Where streamKDynamicSizesPartials() holds, its partial slots
        // alone size the partials everywhere.
        StreamK::Dynamic::KernelArguments resolveStreamKDynamicSplit(Problem const&  problem,
                                                                     Hardware const& hardware,
                                                                     size_t          tiles,
                                                                     bool effectiveDynamic) const;

        // Whether the decomposition, not the grid, sizes the partials: true on
        // the dynamic-queue path, except for handwritten kernels.
        bool streamKDynamicSizesPartials(bool effectiveDynamic) const;

        // The reduction the launch runs: on the dynamic-queue path the
        // decomposition's (dynamicSplit, nullptr elsewhere), otherwise
        // getSKReduction(). Grid selection reads it (the tree-fixup bound and
        // the flag-region clamp), so the workspace query, launch settings and
        // launch summary all pass it to getPersistentGridImpl().
        origami::reduction_t
            streamKLaunchReduction(Problem const&                           problem,
                                   Hardware const&                          hardware,
                                   StreamK::Dynamic::KernelArguments const* dynamicSplit) const;

        // Reasons checkUniformSummationOrder() would refuse this launch.
        // Empty means the launch is row-uniform. requireSynchronizer is the
        // one clause that exists only at solve() (the pointer is not allocated
        // at heuristic time); selection passes false.
        //
        // obstacleToken, when non-null, receives a short stable identifier for
        // whichever clause objected, written by that clause itself rather than
        // recovered from the prose. It points at a string literal with static
        // storage duration and is left untouched when the return value is
        // empty. It exists so a diagnostic can name the reason without parsing
        // the human-readable text, which is free to change.
        std::string uniformSummationOrderLaunchObstacle(
            Problem const&         problem,
            Hardware const&        hardware,
            PersistentLaunchSettings const& launch,
            size_t                 resolvedGlobalAccumulation,
            uint32_t               gsu,
            void const*            synchronizer,
            bool                   requireSynchronizer,
            char const**           obstacleToken = nullptr) const;

        // Launch gate. Call once sk and resolvedGlobalAccumulation are final.
        void checkUniformSummationOrder(Problem const&         problem,
                                        Hardware const&        hardware,
                                        PersistentLaunchSettings const& launch,
                                        size_t                 resolvedGlobalAccumulation,
                                        uint32_t               gsu,
                                        void const*            synchronizer) const;
    };

    template <typename TAct>
    TENSILELITEHOST_EXPORT void setDeviceUserArgs(std::vector<ContractionSolution::Problem> const& problems,
                           ContractionSolution::GroupedInputs const&        inputs,
                           DeviceUserArguments<TAct>*                       args);

    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                                      stream,
                             ContractionSolution::StaticPerformanceModel const& spm);
    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                                    stream,
                             ContractionSolution::ProjectedPerformance const& spm);
    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream& stream, BufferLoadCheckPacket const& st);
    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                      stream,
                                                    GL2PrefetchSAddrCheckPacket const& st);
} // namespace TensileLite
