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

#include <Tensile/Activation.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/ScalarValueTypes.hpp>
#include <Tensile/Tensile.hpp>

#include <Tensile/ContractionProblem_fwd.hpp>
#include <Tensile/ContractionSolution_fwd.hpp>
#include <Tensile/FusedA2A.hpp>
#include <Tensile/FusedA2AKernArg.hpp>

#include <Tensile/TensorDescriptor.hpp>
#include <Tensile/TensorOps.hpp>
#include <Tensile/Utils.hpp>

namespace TensileLite
{
    // The WmmaHiPrec variants of the gfx1250 8-bit float kernels, as the device library stores
    // them. Must match tensilelite/WmmaHighPrecisionVariants.py.
    namespace WmmaHiPrec
    {
        enum : int
        {
            Default    = 0,
            FlipNegate = 1,
            DoubleStep = 2
        };

        inline const char* name(int variant)
        {
            return variant == Default      ? "Default"
                   : variant == FlipNegate ? "FlipNegate"
                   : variant == DoubleStep ? "DoubleStep"
                                           : "unknown";
        }
    }

    /**
 * \addtogroup User defined parameters
 * @{
 */
    // These are parameters that are used in predicate, and also are kernel arguments.
    class TENSILELITEHOST_EXPORT ContractionProblemParameters
    {
    public:
        void setGSU(int16_t gsu)
        {
            m_gsu = gsu;
        }

        int16_t gsu() const
        {
            return m_gsu;
        }

        void setGSUC(bool gsuc)
        {
            m_gsuc = gsuc;
        }

        bool gsuc() const
        {
            return m_gsuc;
        }

        void setGSUWGMRR(bool gsuwgmrr)
        {
            m_gsuwgmrr = gsuwgmrr;
        }

        bool gsuwgmrr() const
        {
            return m_gsuwgmrr;
        }

        void setWgm(int16_t wgm)
        {
            m_wgm = wgm;
        }

        uint8_t wgm() const
        {
            return m_wgm;
        }

        void setWGMXCC(int16_t wgmxcc)
        {
            m_wgmxcc = wgmxcc;
        }

        int16_t wgmxcc() const
        {
            return m_wgmxcc;
        }

        void setWGMXCCG(int16_t wgmxccg)
        {
            m_wgmxccg = wgmxccg;
        }

        int16_t wgmxccg() const
        {
            return m_wgmxccg;
        }

        void setBiasEnum(rocisa::DataType dataType)
        {
            m_biasType = dataType;
        }

        rocisa::DataType biasEnum() const
        {
            return m_biasType;
        }

        void setFactorDim(int factorDim)
        {
            m_factorDim = factorDim;
        }

        int factorDim() const
        {
            return m_factorDim;
        }

        void setActivationEnum(ActivationType activationEnum)
        {
            m_activationType = activationEnum;
        }

        ActivationType activationEnum() const
        {
            return m_activationType;
        }

        void resetInternalArgs()
        {
            // The uniform summation order is deliberately not reset: it is a
            // correctness request from the user, not a tuning override.
            m_gsu = 0;
        }

        // Fallback means if the problem is running with a CU-fallback sol.
        void setFallbackStatus(bool cuFallback)
        {
            m_fallbackStatus = cuFallback;
        }

        bool fallbackStatus() const
        {
            return m_fallbackStatus;
        }

        // Hybrid assignment toggle, read by the host when selecting work
        // assignment at solve time. Values:
        //   0 = OFF  (default; SK3 static unless smCountTarget() > 0, then
        //             the origami hybrid heuristic runs like AUTO),
        //   1 = ON   (SK4 dynamic per-XCD work-queue),
        //   2 = AUTO (always delegate to origami::streamk::select_hybrid_mode;
        //             with smCountTarget() <= 0 contention is unknown, so the
        //             heuristic judges all CUs instead of answering static).
        // Ignored when the chosen solution is not a StreamK=5 hybrid kernel.
        void setStreamKTileSchedulingMode(int streamKTileSchedulingMode)
        {
            m_streamKTileSchedulingMode = streamKTileSchedulingMode;
        }

        int streamKTileSchedulingMode() const
        {
            return m_streamKTileSchedulingMode;
        }

        // AUTO without a CU hint: other work may share the device
        // (origami::problem_t::contention_unknown).
        bool cuContentionUnknown() const
        {
            return m_streamKTileSchedulingMode == 2 && m_smCountTarget <= 0;
        }

        // What the descriptor (HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT) and the handle
        // ask for.
        void setUniformSummationOrder(int uniformSummationOrder)
        {
            if(uniformSummationOrder < -1 || uniformSummationOrder > 1)
            {
                throw std::invalid_argument("uniform summation order must be -1, 0, or 1");
            }
            m_uniformSummationOrder = uniformSummationOrder;
        }

        // A caller's preference, which replaces the order above while it is set; -1 for none.
        void setUniformSummationOrderOverride(int uniformSummationOrder)
        {
            if(uniformSummationOrder < -1 || uniformSummationOrder > 1)
            {
                throw std::invalid_argument("uniform summation order must be -1, 0, or 1");
            }
            m_uniformSummationOrderOverride = uniformSummationOrder;
        }

        int uniformSummationOrder() const
        {
            return m_uniformSummationOrderOverride != -1 ? m_uniformSummationOrderOverride
                                                         : m_uniformSummationOrder;
        }

        // HIPBLASLT_MATMUL_DESC_FAST_ACCUM.
        void setFastAccum(bool fastAccum)
        {
            m_fastAccum = fastAccum;
        }

        bool fastAccum() const
        {
            return m_fastAccum;
        }

        // The WmmaHiPrec of the library variant this problem must run on, for
        // problem types built in variants.
        // Derived on every call because the uniform-summation-order request can still
        // change after the problem is built. An unspecified order (-1) counts as on,
        // since FlipNegate rounds by position and cannot honor one.
        int wmmaHighPrecisionVariant() const
        {
            if(m_groupWmmaHighPrecisionVariant >= 0)
                return m_groupWmmaHighPrecisionVariant;
            if(m_fastAccum)
                return WmmaHiPrec::Default;
            return uniformSummationOrder() == 0 ? WmmaHiPrec::FlipNegate : WmmaHiPrec::DoubleStep;
        }

        // The variant that the whole grouped call of this gemm runs, which replaces the gemm's
        // own; -1 for none. See ContractionProblemGroupedGemm::shareFastAccum.
        void setGroupWmmaHighPrecisionVariant(int variant)
        {
            m_groupWmmaHighPrecisionVariant = variant;
        }

        // True when ScaleAlphaVec points to one device scalar which must be
        // broadcast across the output tensor, rather than to a per-row vector.
        void setDeviceScalarAlpha(bool deviceScalarAlpha)
        {
            m_deviceScalarAlpha = deviceScalarAlpha;
        }

        bool deviceScalarAlpha() const
        {
            return m_deviceScalarAlpha;
        }

        // Launch cluster shape request for a runtime-ClusterDim solution (SizeMapping::clusterDimRuntime).
        // {0, 0} (default) lets the solution choose: TENSILE_CLUSTER_DIM, else origami::select_cluster_dim
        // when hardware is available, else the representative shape.
        // Like smCountTarget it is a request, not a tuning override: resetInternalArgs() keeps it.
        // Ignored by solutions with a compile-time ClusterDim.
        void setClusterDimRequest(uint32_t cs, uint32_t ck)
        {
            m_clusterDimRequestX = cs;
            m_clusterDimRequestY = ck;
        }

        uint32_t clusterDimRequestX() const
        {
            return m_clusterDimRequestX;
        }

        uint32_t clusterDimRequestY() const
        {
            return m_clusterDimRequestY;
        }

        void setSmCountTarget(int smCountTarget)
        {
            m_smCountTarget = smCountTarget;
        }

        int smCountTarget() const
        {
            return m_smCountTarget;
        }

        // CU-occupancy probe target for kernels built with SupportOccupancyProbe.
        // A 1-D grid below minGrid is padded to it with probe-only WGs; any
        // other grid below it gets a null probe address.
        void setOccupancyProbe(void* addr, uint32_t epoch, uint32_t minGrid)
        {
            m_occupancyProbeAddr    = addr;
            m_occupancyProbeEpoch   = epoch;
            m_occupancyProbeMinGrid = minGrid;
        }

        void* occupancyProbeAddr() const
        {
            return m_occupancyProbeAddr;
        }

        uint32_t occupancyProbeEpoch() const
        {
            return m_occupancyProbeEpoch;
        }

        uint32_t occupancyProbeMinGrid() const
        {
            return m_occupancyProbeMinGrid;
        }

    private:
        int16_t          m_gsu            = 0; // default value
        bool             m_gsuc           = false; // default value
        bool             m_gsuwgmrr       = false; // default value
        int16_t          m_wgm            = 0; // default value
        int16_t          m_wgmxcc         = 0; // default value
        int16_t          m_wgmxccg        = 0; // default value
        rocisa::DataType m_biasType       = rocisa::DataType::None;
        int              m_factorDim      = 0;
        ActivationType   m_activationType = ActivationType::None;
        bool             m_fallbackStatus = false; // default value
        int              m_streamKTileSchedulingMode = 0; // SK5 hybrid mode tri-state (OFF default)
        int              m_smCountTarget = 0;
        uint32_t         m_clusterDimRequestX = 0; // 0: no request
        uint32_t         m_clusterDimRequestY = 0;
        bool             m_deviceScalarAlpha = false; // correctness request; not reset by tuning
        int              m_uniformSummationOrder = -1; // default value
        int              m_uniformSummationOrderOverride = -1; // see setUniformSummationOrderOverride
        int              m_groupWmmaHighPrecisionVariant = -1; // see setGroupWmmaHighPrecisionVariant
        bool             m_fastAccum             = true; // correctness request; not reset by tuning
        void*            m_occupancyProbeAddr    = nullptr;
        uint32_t         m_occupancyProbeEpoch   = 0;
        uint32_t         m_occupancyProbeMinGrid = 0;
    };

    /**
     * \addtogroup Problem
     * @{
     */
    class TENSILELITEHOST_EXPORT ContractionProblemGemm;

    struct ConstantDescriptor
    {
        std::string      name;
        rocisa::DataType dataType;
    };

    class TENSILELITEHOST_EXPORT ContractionProblem : public Problem
    {
    public:
        ContractionProblem(size_t size, size_t workspaceSize = 0);

        /**
         * Return vector of TensorDescriptor.
         */
        std::vector<TensorDescriptor> const& tensors() const
        {
            return m_tensors;
        }

        /**
         * Return a TensorDescriptor.
         */
        virtual TensorDescriptor const& tensor(int idx) const
        {
            return m_tensors[idx];
        }

        virtual void resetTensor(int                           idx,
                                 rocisa::DataType              type,
                                 std::initializer_list<size_t> sizes,
                                 std::initializer_list<size_t> strides)
        {
            auto& tensor = m_tensors[idx];
            tensor.setDataType(type);
            tensor.resize(sizes, strides);
        }

        /**
         * Return vector of constant datatype.
         */
        virtual std::vector<ConstantDescriptor> const constants() const = 0;

        void setWorkspaceSize(size_t size)
        {
            m_workspaceSize = size;
        }

        size_t workspaceSize() const
        {
            return m_workspaceSize;
        }

        void setWorkspaceSizeGroupedGemm(size_t size)
        {
            m_workspaceSizeGroupedGemm = size;
        }

        size_t workspaceSizeGroupedGemm() const
        {
            return m_workspaceSizeGroupedGemm;
        }

        void setF32XdlMathOp(rocisa::DataType value)
        {
            m_f32XdlMathOp = value;
        }

        rocisa::DataType f32XdlMathOp() const
        {
            return m_f32XdlMathOp;
        }

        void setComputeInputTypeA(rocisa::DataType value)
        {
            m_computeInputTypeA = value;
        }

        rocisa::DataType computeInputTypeA() const
        {
            return m_computeInputTypeA;
        }

        void setComputeInputTypeB(rocisa::DataType value)
        {
            m_computeInputTypeB = value;
        }

        rocisa::DataType computeInputTypeB() const
        {
            return m_computeInputTypeB;
        }

        void setUseDeviceUserArguments(bool use)
        {
            m_useDeviceUserArguments = use;
        }

        bool getUseDeviceUserArguments() const
        {
            return m_useDeviceUserArguments;
        }

        uint32_t world() const
        {
            return m_world;
        }

        void setWorld(uint32_t world)
        {
            m_world = world;
        }

    protected:
        friend class ContractionProblemGemm;
        std::vector<TensorDescriptor> m_tensors;
        std::vector<std::string>      m_names;

        size_t m_workspaceSize            = std::numeric_limits<size_t>::max();
        size_t m_workspaceSizeGroupedGemm = std::numeric_limits<size_t>::max();

        rocisa::DataType m_f32XdlMathOp;
        rocisa::DataType m_computeInputTypeA;
        rocisa::DataType m_computeInputTypeB;

        bool m_useDeviceUserArguments = false;

        uint32_t m_world = 1;
    };

    /**
     * Describes a tensor contraction in by using TensorDescriptor objects for
     * each input or output tensor as well as indices describing transposes,
     * summations, etc. This is decoupled from any particular pointers, which
     * are provided in ContractionInputs objects.
     */
    class TENSILELITEHOST_EXPORT ContractionProblemGemm : public ContractionProblem
    {
    public:
        enum TENSOR : int
        {
            A             = 0,
            B             = 1,
            C             = 2,
            D             = 3,
            E             = 4,
            BIAS          = 5,
            SCALEA        = 6,
            SCALEB        = 7,
            SCALEC        = 8,
            SCALED        = 9,
            SCALEALPHAVEC = 10,
            METADATA      = 11,
            Synchronizer  = 12,
            AMAXD         = 13,
            COMPRESSED    = 14,
            MXSA          = 15,
            MXSB          = 16,
            GATE_RESIDUAL = 17,
            // Packed per-group zero-points; see setW4A16ScaleBlockSizeA for layout.
            SCALEZEROA    = 18,
            A2A_BUF       = 19,
            TENSOR_COUNT
        };

        enum CONST : int
        {
            ALPHA    = 0,
            BETA     = 1,
            ACTALPHA = 2,
            ACTBETA  = 3,
            CONST_COUNT
        };

        enum BATCHMODE : int
        {
            STRIDED = 0,
            POINTER_ARRAY = 1,
            BATCHMODE_COUNT
        };
        using Solution = ContractionSolution;
        using Inputs   = ContractionInputs;

        ContractionProblemGemm()
            : ContractionProblem(ContractionProblemGemm::TENSOR::TENSOR_COUNT) {};

        /**
         * Represents a pair of free indices in a tensor contraction.
         */
        struct FreeIndex
        {
            bool   isA; //< True=index is in A; False=index is in B
            size_t i; //< Dimension in A or B (depending on isA)
            size_t c; //< Dimension of C which corresponds for this index
            size_t d; //< Dimension of D which corresponds for this index
        };
        using FreeIndices = std::vector<FreeIndex>;

        /**
         * Represents a batched index in a tensor contraction.
         */
        struct BatchIndex
        {
            size_t a, b, c, d;
        };
        using BatchIndices = std::vector<BatchIndex>;

        /**
        * Represents a bound (or summed) index in a tensor contraction.
        */
        struct BoundIndex
        {
            BoundIndex(size_t xa = 0, size_t xb = 0, bool aMirror = false, bool bMirror = false)
                : a(xa)
                , b(xb)
                , aMirror(aMirror)
                , bMirror(bMirror) {};
            size_t a, b; //! positions in a or b tensor
            bool   aMirror, bMirror;
        };
        using BoundIndices = std::vector<BoundIndex>;

        virtual std::string description() const;

        /**
         * Create a single, non-transposed 1-by-k times k-by-1 GEMM with packed
         * operands and scalar C/D. A/B and their compute-input types use
         * inputType; C/D use outputType. Alpha/beta types are set separately.
         */
        static ContractionProblemGemm GEMM_InnerProduct(rocisa::DataType inputType,
                                                        rocisa::DataType outputType,
                                                        size_t           k,
                                                        double           beta);

        /**
        * Create a ContractionProblemGemm representing a batched GEMM, specifying
        * strides between matrices.
        */
        static ContractionProblemGemm GEMM_Strides(bool             transA,
                                                   bool             transB,
                                                   rocisa::DataType aType,
                                                   rocisa::DataType bType,
                                                   rocisa::DataType cType,
                                                   rocisa::DataType dType,
                                                   size_t           m,
                                                   size_t           n,
                                                   size_t           k,
                                                   size_t           batchSize,
                                                   size_t           lda,
                                                   size_t           aStride,
                                                   size_t           ldb,
                                                   size_t           bStride,
                                                   size_t           ldc,
                                                   size_t           cStride,
                                                   size_t           ldd,
                                                   size_t           dStride,
                                                   double           beta);

        /**
         * Create a ContractionProblemGemm representing a batched SGEMM, with
         * leading dimensions, but no strides.
         */
        static ContractionProblemGemm GEMM(bool   transA,
                                           bool   transB,
                                           size_t m,
                                           size_t n,
                                           size_t k,
                                           size_t lda,
                                           size_t ldb,
                                           size_t ldc,
                                           double beta,
                                           bool   unused,
                                           size_t batchCount);

        static ContractionProblemGemm GEMM_Strides(bool             transA,
                                                   bool             transB,
                                                   rocisa::DataType aType,
                                                   rocisa::DataType bType,
                                                   rocisa::DataType cType,
                                                   rocisa::DataType dType,
                                                   size_t           m,
                                                   size_t           n,
                                                   size_t           k,
                                                   size_t           batchSize,
                                                   size_t           lda,
                                                   size_t           aStride,
                                                   size_t           ldb,
                                                   size_t           bStride,
                                                   size_t           ldc,
                                                   size_t           cStride,
                                                   size_t           ldd,
                                                   size_t           dStride,
                                                   double           beta,
                                                   TensorOps const& aOps,
                                                   TensorOps const& bOps,
                                                   TensorOps const& cOps,
                                                   TensorOps const& dOps);

        /**
         * Create a ContractionProblemGemm representing a batched SGEMM, with
         * leading dimensions, but no strides.
         */
        static ContractionProblemGemm GEMM(bool   transA,
                                           bool   transB,
                                           size_t m,
                                           size_t n,
                                           size_t k,
                                           size_t lda,
                                           size_t offsetA,
                                           size_t ldb,
                                           size_t offsetB,
                                           size_t ldc,
                                           size_t offsetC,
                                           double beta,
                                           bool   unused,
                                           size_t batchCount);

        /**
         * Create a ContractionProblemGemm representing a batched GEMM based on the
         * dimensions of each of the tensors.
         */
        static ContractionProblemGemm GEMM(bool                    transA,
                                           bool                    transB,
                                           TensorDescriptor const& a,
                                           TensorOps const&        aOps,
                                           TensorDescriptor const& b,
                                           TensorOps const&        bOps,
                                           TensorDescriptor const& c,
                                           TensorOps const&        cOps,
                                           TensorDescriptor const& d,
                                           TensorOps const&        dOps,
                                           double                  beta);

        /**
         * Converts an identifier such as `Contraction_l_AlikC_Bjlk_Cijk_Dijk`
         * into a set of indices and operations.
         */
        static void IdentifierToIndices(std::string const& identifier,
                                        FreeIndices&       freeIndices,
                                        BatchIndices&      batchIndices,
                                        BoundIndices&      boundIndices,
                                        TensorOps&         aOps,
                                        TensorOps&         bOps,
                                        TensorOps&         cOps,
                                        TensorOps&         dOps);

        /**
         * Create a ContractionProblemGemm from a definition of each index, the
         * size of each index, the strides of each tensor, and any operations.
         *
         * @param freeIndices  Free indices
         * @param batchIndices Batch indices
         * @param boundIndices Bound indices
         * @param indexSizes   Size of each index, in the order of appearance in
         *                     the D tensor.
         *
         * @param aType    Data type of A
         * @param aStrides Strides of A
         * @param aOps     Operations to apply to A as it is read
         *
         * @param bType    Data type of B
         * @param bStrides Strides of B
         * @param bOps     Operations to apply to B as it is read
         *
         * @param cType    Data type of C
         * @param cStrides Strides of C
         * @param cOps     Operations to apply to C as it is read
         *
         * @param dType    Data type of D
         * @param dStrides Strides of D
         * @param dOps     Operations to apply to D as it is read
         *
         * @param beta Representative value of beta. Is only used to possibly
         *             select a more efficient kernel if we know that
         *             `beta == 0` or `beta == 1`.
         */
        static ContractionProblemGemm FromIndexSizes(FreeIndices const&         freeIndices,
                                                     BatchIndices const&        batchIndices,
                                                     BoundIndices const&        boundIndices,
                                                     std::vector<size_t> const& indexSizes,
                                                     rocisa::DataType           aType,
                                                     std::vector<size_t> const& aStrides,
                                                     TensorOps const&           aOps,
                                                     rocisa::DataType           bType,
                                                     std::vector<size_t> const& bStrides,
                                                     TensorOps const&           bOps,
                                                     rocisa::DataType           cType,
                                                     std::vector<size_t> const& cStrides,
                                                     TensorOps const&           cOps,
                                                     rocisa::DataType           dType,
                                                     std::vector<size_t> const& dStrides,
                                                     TensorOps const&           dOps,
                                                     double                     beta);

        /**
         * Create a ContractionProblemGemm based on an operation identifier such as
         * `Contraction_l_AlikC_Bjlk_Cijk_Dijk` and individual index sizes.
         *
         * @param operationIdentifier String that represents this exact
         *                            operation in terms of transposes, data
         *                            types, and operations.
         * @param indexSizes   Size of each index, in the order of appearance in
         *                     the D tensor.
         *
         * @param aType    Data type of A
         * @param aStrides Strides of A
         *
         * @param bType    Data type of B
         * @param bStrides Strides of B
         *
         * @param cType    Data type of C
         * @param cStrides Strides of C
         *
         * @param dType    Data type of D
         * @param dStrides Strides of D
         *
         * @param beta Representative value of beta. Is only used to possibly
         *             select a more efficient kernel if we know that
         *             `beta == 0` or `beta == 1`.
         */
        static ContractionProblemGemm FromIndexSizes(std::string const&         operationIdentifier,
                                                     std::vector<size_t> const& indexSizes,
                                                     rocisa::DataType           aType,
                                                     std::vector<size_t> const& aStrides,
                                                     rocisa::DataType           bType,
                                                     std::vector<size_t> const& bStrides,
                                                     rocisa::DataType           cType,
                                                     std::vector<size_t> const& cStrides,
                                                     rocisa::DataType           dType,
                                                     std::vector<size_t> const& dStrides,
                                                     double                     beta);

        /**
         * Create a dummy ContractionProblemGemm to get the information of the problem type.
         */
        static ContractionProblemGemm GetDummy();

        ContractionProblemGemm(TensorDescriptor const& a,
                               TensorDescriptor const& b,
                               TensorDescriptor const& c,
                               TensorDescriptor const& d,
                               TensorDescriptor const& e,
                               TensorDescriptor const& bias,
                               TensorDescriptor const& scaleA,
                               TensorDescriptor const& scaleB,
                               TensorDescriptor const& scaleC,
                               TensorDescriptor const& scaleD,
                               TensorDescriptor const& scaleAlphaVec,
                               FreeIndices const&      freeIndices,
                               BatchIndices const&     batchIndices,
                               BoundIndices const&     boundIndices,
                               double                  beta,
                               size_t                  workspaceSize = 0,
                               TensorDescriptor const& gate = TensorDescriptor()
                               );

        ContractionProblemGemm(TensorDescriptor const& a,
                               TensorDescriptor const& b,
                               TensorDescriptor const& c,
                               TensorDescriptor const& d,
                               TensorDescriptor const& e,
                               TensorDescriptor const& bias,
                               TensorDescriptor const& scaleA,
                               TensorDescriptor const& scaleB,
                               TensorDescriptor const& scaleC,
                               TensorDescriptor const& scaleD,
                               TensorDescriptor const& scaleAlphaVec,
                               FreeIndices const&      freeIndices,
                               BatchIndices const&     batchIndices,
                               BoundIndices const&     boundIndices,
                               double                  beta,
                               TensorOps const&        aOps,
                               TensorOps const&        bOps,
                               TensorOps const&        cOps,
                               TensorOps const&        dOps,
                               size_t                  workspaceSize = 0,
                               TensorDescriptor const& gate = TensorDescriptor()
                               );
        
        
         //! Returns size given original index assignment (in range
        //! 0..NumIndicesC+boundSizes)
        size_t size(size_t idx) const;

        size_t freeSizeA(size_t idx) const;
        size_t freeSizeB(size_t idx) const;

        size_t batchSize(size_t idx) const;
        size_t boundSize(size_t idx) const;

        size_t toAPos(size_t idx) const;
        size_t toBPos(size_t idx) const;

        // Translate specified index into a position of that index in the d tensor.
        // Since d tensor order is always index order this is 1:1 translation if the
        // index is in-bounds:
        size_t toDPos(size_t idx) const
        {
            if(idx < d().dimensions())
                return idx;
            else
                throw std::runtime_error("requested index not in D");
        }

        size_t toBoundsPos(size_t idx) const
        {
            if(idx < d().dimensions())
                throw std::runtime_error("invalid bounds index (is free or batch)");
            else if(idx > d().dimensions() + boundIndices().size())
                throw std::runtime_error("invalid bounds index (out-of-bounds)");
            else
                return idx - d().dimensions();
        }

        std::vector<size_t> const& problemSizes() const
        {
            return m_problemSizes;
        }

        std::vector<size_t> const& problemStrides() const
        {
            return m_problemStrides;
        }

        void setCEqualsD(bool cEqualsD)
        {
            m_cEqualsD = cEqualsD;
        }

        bool cEqualsD() const
        {
            return m_cEqualsD;
        }

        void setAlphaType(rocisa::DataType type)
        {
            m_alphaType = type;
        }

        rocisa::DataType alphaType() const
        {
            return m_alphaType;
        }

        void setAlphaRestriction(ScalarValue alpha)
        {
            m_alphaRestriction = alpha;
        }

        ScalarValue alphaRestriction() const
        {
            return m_alphaRestriction;
        }

        void setBetaType(rocisa::DataType type)
        {
            m_betaType = type;
        }

        rocisa::DataType betaType() const
        {
            return m_betaType;
        }

        rocisa::DataType computeType() const
        {
            return m_betaType;
        }

        float computeTypeElementSize() const
        {
            return DataTypeInfo::Get(m_betaType).elementSize;
        }

        void setUseE(bool useE)
        {
            m_useE = useE;
        }

        void setOutputAmaxD(bool outputAmaxD)
        {
            m_outputAmaxD = outputAmaxD;
        }

        void setOutputPeerD(bool outputPeerD)
        {
            m_outputPeerD = outputPeerD;
        }

        void setUseBias(int useBias)
        {
            m_useBias = useBias;
        }

        void setUseGateResidual(bool useGateResidual)
        {
            m_useGateResidual = useGateResidual;
        }

        void setUseScaleAB(std::string useScaleAB)
        {
            m_useScaleAB = useScaleAB;
        }

        /// Shape SCALEA as [rows][kGroups], where rows=M and kGroups=ceil(K/blockSize).
        void setW4A16ScaleBlockSizeA(int              blockSize,
                                    rocisa::DataType scaleType,
                                    size_t           rows,
                                    size_t           kGroups,
                                    bool             zeroPoint = false)
        {
            m_scaleBlockSizeA  = blockSize;
            m_scaleZeroPointA  = blockSize ? zeroPoint : false;
            if(blockSize)
            {
                m_scaleAType = scaleType;
                m_tensors[ContractionProblemGemm::TENSOR::SCALEA]
                    = {"scaleA", scaleType, {kGroups, rows}, {1, kGroups}};

                if(zeroPoint)
                {
                    // Eight output rows per uint32 word, with K-groups contiguous.
                    // Word (m/8)*kGroups+g holds m in bits 4*(m%8)..4*(m%8)+3.
                    size_t zeroBytes = CeilDivide<size_t>(rows, 8) * kGroups * 4;
                    m_tensors[ContractionProblemGemm::TENSOR::SCALEZEROA]
                        = {"scaleZeroA", rocisa::DataType::Int8, {zeroBytes}, {1}};
                }
            }
        }

        /// Int4 weight encoding of A.
        enum class Int4Encoding : int
        {
            /// Two's-complement int4 in [-8, 7], nibbles in K order.
            Signed = 0,
            /// Unsigned int4 in K order; implicit zero-point 8 without a zero-point tensor.
            UnsignedBias8 = 1,
        };

        friend std::ostream& operator<<(std::ostream& stream, Int4Encoding encoding)
        {
            switch(encoding)
            {
            case Int4Encoding::Signed:
                return stream << "Signed";
            case Int4Encoding::UnsignedBias8:
                return stream << "UnsignedBias8";
            }
            return stream << "Invalid(" << static_cast<int>(encoding) << ")";
        }

        void setInt4EncodingA(Int4Encoding encoding)
        {
            m_int4EncodingA = encoding;
        }

        Int4Encoding int4EncodingA() const
        {
            return m_int4EncodingA;
        }

        int scaleBlockSizeA() const
        {
            return m_scaleBlockSizeA;
        }

        bool scaleZeroPointA() const
        {
            return m_scaleZeroPointA;
        }

        void setUseScaleCD(bool useScaleCD)
        {
            m_useScaleCD = useScaleCD;
        }

        void setUseScaleAlphaVec(int useScaleAlphaVec)
        {
            m_useScaleAlphaVec = useScaleAlphaVec;
        }

        bool useE() const
        {
            return m_useE;
        }

        bool outputAmaxD() const
        {
            return m_outputAmaxD;
        }

        bool outputPeerD() const
        {
            return m_outputPeerD;
        }

        int useBias() const
        {
            return m_useBias;
        }

        bool useGateResidual() const
        {
            return m_useGateResidual;
        }

        rocisa::DataType gateType() const
        {
            return m_gateType;
        }

        std::string useScaleAB() const
        {
            return m_useScaleAB;
        }

        bool useScaleCD() const
        {
            return m_useScaleCD;
        }

        int useScaleAlphaVec() const
        {
            return m_useScaleAlphaVec;
        }

        void setE(rocisa::DataType           type,
                  std::vector<size_t> const& sizes,
                  std::vector<size_t> const& strides,
                  bool                       isOutput = false)
        {
            m_auxType = type;
            if(type != rocisa::DataType::None && m_useE)
            {
                // Currently only supports offset = 0
                m_tensors[ContractionProblemGemm::TENSOR::E]
                    = {"e", type, sizes.begin(), sizes.end(), strides.begin(), strides.end()};
                m_tensors[ContractionProblemGemm::TENSOR::E].setAsOutput(isOutput);
            }
        }

        void setBias(rocisa::DataType               type,
                     size_t                         length,
                     size_t                         stride,
                     bool                           isOutput  = false,
                     ContractionProblemGemm::TENSOR src       = ContractionProblemGemm::TENSOR::D,
                     int                            factorDim = 0)
        {
            setParams().setBiasEnum(type);
            setParams().setFactorDim(factorDim);
            m_biasSrc = src;
            if(type != rocisa::DataType::None && m_useBias)
            {
                size_t batchIdx = 2;
                for(size_t j = 0; j < m_batchIndices.size(); j++)
                {
                    switch(m_biasSrc)
                    {
                    case 0:
                        batchIdx = m_batchIndices[j].a;
                        break;
                    case 1:
                        batchIdx = m_batchIndices[j].b;
                        break;
                    case 2:
                        batchIdx = m_batchIndices[j].c;
                        break;
                    case 3:
                        batchIdx = m_batchIndices[j].d;
                        break;
                    default:
                        break;
                    }
                }
                m_tensors[ContractionProblemGemm::TENSOR::BIAS]
                    = {"bias",
                       type,
                       {length, 1, m_tensors[m_biasSrc].sizes()[batchIdx]},
                       {1, length, stride}};
                m_tensors[ContractionProblemGemm::TENSOR::BIAS].setAsOutput(isOutput);
            }
        }

        ContractionProblemGemm::TENSOR biasSrc() const
        {
            return m_biasSrc;
        }

        // Gate residual tensor: same sizes/order as D, own type (default = A's type) and strides.
        // sizes and strides follow D's layout; caller may override strides for custom ld/stride.
        void setGateResidual(rocisa::DataType           type,
                             std::vector<size_t> const& sizes,
                             std::vector<size_t> const& strides)
        {
            // Default type to A's datatype when caller passes None
            rocisa::DataType resolvedType
                = (type == rocisa::DataType::None) ? m_tensors[TENSOR::A].dataType() : type;
            m_gateType = resolvedType;
            if(m_useGateResidual)
            {
                m_tensors[ContractionProblemGemm::TENSOR::GATE_RESIDUAL]
                    = {"gate",
                       resolvedType,
                       sizes.begin(),
                       sizes.end(),
                       strides.begin(),
                       strides.end()};
            }
        }

        void setScaleA(rocisa::DataType type, size_t length)
        {
            // Preserve the group-scale descriptor set by setW4A16ScaleBlockSizeA.
            if(m_scaleBlockSizeA)
                return;
            m_scaleAType = type;
            if(type != rocisa::DataType::None && !m_useScaleAB.empty())
            {
                m_tensors[ContractionProblemGemm::TENSOR::SCALEA]
                    = {"scaleA", m_scaleAType, {length}, {1, length}};
            }
        }

        void setScaleB(rocisa::DataType type, size_t length)
        {
            m_scaleBType = type;
            if(type != rocisa::DataType::None && !m_useScaleAB.empty())
            {
                m_tensors[ContractionProblemGemm::TENSOR::SCALEB]
                    = {"scaleB", m_scaleBType, {length}, {1, length}};
            }
        }

        void setScaleC(rocisa::DataType type)
        {
            m_scaleCType = type;
            if(type != rocisa::DataType::None && m_useScaleCD)
            {
                m_tensors[ContractionProblemGemm::TENSOR::SCALEC]
                    = {"scaleC", m_scaleCType, {1}, {1, 1}};
            }
        }

        void setScaleD(rocisa::DataType type)
        {
            m_scaleDType = type;
            if(type != rocisa::DataType::None && m_useScaleCD)
            {
                m_tensors[ContractionProblemGemm::TENSOR::SCALED]
                    = {"scaleD", m_scaleDType, {1}, {1, 1}};
            }
        }

        void setScaleAlphaVec(rocisa::DataType type, size_t length, int factorDim = 0)
        {
            m_scaleAlphaVecType = type;
            if(type != rocisa::DataType::None && m_useScaleAlphaVec)
            {
                setParams().setFactorDim(factorDim);
                m_tensors[ContractionProblemGemm::TENSOR::SCALEALPHAVEC]
                    = {"scaleAlphaVec", m_scaleAlphaVecType, {length}, {1, length}};
            }
        }

        void setAmaxD(rocisa::DataType type, bool isOutput = false)
        {
            if(type != rocisa::DataType::None && m_outputAmaxD)
            {
                m_tensors[ContractionProblemGemm::TENSOR::AMAXD] = {"amaxD", type, {1}, {1, 1}};
                m_tensors[ContractionProblemGemm::TENSOR::AMAXD].setAsOutput(isOutput);
            }
        }

        void setSynchronizer(rocisa::DataType type, size_t length)
        {
            if(type != rocisa::DataType::None)
            {
                m_tensors[ContractionProblemGemm::TENSOR::Synchronizer]
                    = {"Synchronizer", type, {length}, {1, length}};
            }
        }

        void setBetaRestriction(ScalarValue beta)
        {
            m_betaRestriction = beta;
        }

        ScalarValue betaRestriction() const
        {
            return m_betaRestriction;
        }

        void setStridedBatched(bool value)
        {
            m_stridedBatched = value;
        }

        bool stridedBatched() const
        {
            return m_stridedBatched;
        }

        void setBatchMode(ContractionProblemGemm::BATCHMODE value)
        {
            batch_Mode = value;
        }

        ContractionProblemGemm::BATCHMODE batchMode() const
        {
            return batch_Mode;
        }

        void setGroupedGemm(bool value)
        {
            m_groupedGemm = value;
        }

        void setGroupedGemmCount(int value)
        {
            m_groupedGemmCount = value;
        }

        int groupedGemmCount() const
        {
            return m_groupedGemmCount;
        }

        bool groupedGemm() const
        {
            return m_groupedGemm;
        }

        void setHighPrecisionAccumulate(bool value)
        {
            m_highPrecisionAccumulate = value;
        }

        bool highPrecisionAccumulate() const
        {
            return m_highPrecisionAccumulate;
        }

        void setSparse(int value, int layout)
        {
            m_sparse = value;
            m_metadataLayout = layout;
            normalizeSparse();
        }

        int sparse() const
        {
            return m_sparse;
        }

        int metadataLayout() const
        {
            return m_metadataLayout;
        }

        void setKernelLanguage(KernelLanguage value)
        {
            m_kernelLanguage = value;
        }
        KernelLanguage kernelLanguage() const
        {
            return m_kernelLanguage;
        }

        void setPerformanceMetric(PerformanceMetric value)
        {
            m_performanceMetric = value;
        }

        PerformanceMetric performanceMetric() const
        {
            const int experimental = Debug::Instance().useExperimentalSelection();
            auto      option       = static_cast<ExperimentalOption>(experimental);

            switch(option)
            {
            case ExperimentalOption::None:
                return m_performanceMetric;

            case ExperimentalOption::MLP:
                return PerformanceMetric::ExperimentalMLP;

            case ExperimentalOption::StreamK:
                return PerformanceMetric::ExperimentalStreamK;

            default:
                // warning?
                return m_performanceMetric;
            }
        }

        void setDeterministicMode(bool value)
        {
            m_deterministicMode = value;
        }
        bool deterministicMode() const
        {
            return m_deterministicMode;
        }

        void setUseGradient(bool value)
        {
            m_useGradient = value;
        }

        bool useGradient() const
        {
            return m_useGradient;
        }

        void setActivationType(ActivationType activationtype)
        {
            m_activationType = activationtype;
        }

        ActivationType activationType() const
        {
            return m_activationType;
        }

        void setActivationComputeType(rocisa::DataType value)
        {
            m_activationComputeType = value;
        }

        rocisa::DataType activationComputeType() const
        {
            return m_activationComputeType;
        }

        void setActivationNoGuard(bool value)
        {
            m_activationNoGuard = value;
        }

        bool activationNoGuard() const
        {
            return m_activationNoGuard;
        }

        void setAOps(TensorOps const& newAOps)
        {
            m_aOps = newAOps; 
        }

        void setBOps(TensorOps const& newBOps)
        {
            m_bOps = newBOps; 
        }

        void setCOps(TensorOps const& newCOps)
        {
            m_cOps = newCOps; 
        }

        void setDOps(TensorOps const& newDOps)
        {
            m_dOps = newDOps; 
        }

        // Get/set ContractionProblem parameters
        ContractionProblemParameters& setParams()
        {
            return m_params;
        }

        const ContractionProblemParameters& getParams() const
        {
            return m_params;
        }

        /// Largest of the free and bound indices.  Does not include batch size.
        size_t maxProblemSize() const
        {
            return m_maxProblemSize;
        }

        /// mxBlockFree is the extent of one scaling tile along the free dimension
        /// (M for A, N for B); mxBlock is its extent along the bound (K)
        /// dimension. mxBlockFree == 1 is the original 1xmxBlock layout, one
        /// scale per (row, K-block).
        void setMXScaleA(rocisa::DataType    mxType,
                         int                 mxBlock,
                         std::vector<size_t> saStride              = {},
                         bool                padScaleTensorFreeDim = true,
                         int                 mxBlockFree           = 1);

        /// Scales per row of an MX scale tensor: K in blocks of mxBlock, padded as
        /// setMXScaleA and setMXScaleB pad the bound dimension.
        static size_t mxScaleKBlocks(size_t k, int mxBlock, bool padScaleTensorFreeDim);

        rocisa::DataType mxTypeA() const
        {
            return m_mxTypeA;
        }

        void setMXScaleB(rocisa::DataType    mxType,
                         int                 mxBlock,
                         std::vector<size_t> sbStride              = {},
                         bool                padScaleTensorFreeDim = true,
                         int                 mxBlockFree           = 1);

        rocisa::DataType mxTypeB() const
        {
            return m_mxTypeB;
        }

        bool swizzleTensorA() const
        {
            return m_swizzleTensorA;
        }

        bool swizzleTensorB() const
        {
            return m_swizzleTensorB;
        }

        void setSwizzleTensorA(bool swizzle)
        {
            m_swizzleTensorA = swizzle;
        }

        void setSwizzleTensorB(bool swizzle)
        {
            m_swizzleTensorB = swizzle;
        }

        // MXScaleFormat id of the host scale layout (see Contractions.py).
        // 0 for every layout the host does not tell apart.
        int mxScaleFormat() const
        {
            return m_mxScaleFormat;
        }

        void setMXScaleFormat(int format)
        {
            m_mxScaleFormat = format;
        }

        FusedA2A fusedA2A() const
        {
            return m_fusedA2A;
        }

        void setFusedA2A(FusedA2A mode)
        {
            m_fusedA2A = mode;
        }

        int64_t fusedA2AExtent() const
        {
            return m_fusedA2AExtent;
        }

        void setFusedA2AExtent(int64_t extent)
        {
            m_fusedA2AExtent = extent;
        }

        bool a2aStagingKeep() const
        {
            return m_a2aStagingKeep;
        }

        void setA2AStagingKeep(bool keep)
        {
            m_a2aStagingKeep = keep;
        }

        // GemmA2A: [W][N][extent/W] recv in D's type. A2AGemm: [N][extent] gathered B in B's type.
        // GemmRS: [W][N/W][M] in D's type.
        void setA2ABuf()
        {
            const size_t tokens = freeSizeB(0);
            if(m_fusedA2A == FusedA2A::A2AGemm)
            {
                const size_t k = m_fusedA2AExtent;
                m_tensors[ContractionProblemGemm::TENSOR::A2A_BUF]
                    = {"a2aBuf",
                       m_tensors[ContractionProblemGemm::TENSOR::B].dataType(),
                       {k, tokens},
                       {1, k}};
                return;
            }
            const size_t world = m_world;
            if(m_fusedA2A == FusedA2A::GemmRS)
            {
                const size_t m    = freeSizeA(0);
                const size_t segN = tokens / world;
                m_tensors[ContractionProblemGemm::TENSOR::A2A_BUF]
                    = {"a2aBuf",
                       m_tensors[ContractionProblemGemm::TENSOR::D].dataType(),
                       {m, segN, world},
                       {1, m, m * segN}};
                return;
            }
            const size_t shard = m_fusedA2AExtent / world;
            m_tensors[ContractionProblemGemm::TENSOR::A2A_BUF]
                = {"a2aBuf",
                   m_tensors[ContractionProblemGemm::TENSOR::D].dataType(),
                   {shard, tokens, world},
                   {1, shard, shard * tokens}};
        }

        size_t mxBlockA() const
        {
            return m_mxBlockA;
        }

        size_t mxBlockB() const
        {
            return m_mxBlockB;
        }

        /// True when the MX scale buffer for A that this caller hands to an
        /// *external* custom kernel is packed with the compact ceil(K/mxBlock)
        /// leading dimension, even though mxsa() carries the gfx950 padding
        /// setMXScaleA applies for the Tensile-generated HostPreSwizzle kernels.
        ///
        /// Each operand is declared on its own because hipBLASLt takes the A and
        /// B scale formats independently. hipBLASLt sets it for every MX format
        /// except Block_32_UE8M0_32_8_EXT, whose buffer the caller pre-swizzled
        /// into the padded gfx950 layout. The TensileLite benchmark client leaves
        /// it false: it allocates the scale buffer from the padded descriptor and
        /// hands that same buffer to the custom kernel.
        void setCustomKernelMXScaleAIsPacked(bool packed)
        {
            m_customKernelMXScaleAIsPacked = packed;
        }

        /// As setCustomKernelMXScaleAIsPacked, for B and mxsb().
        void setCustomKernelMXScaleBIsPacked(bool packed)
        {
            m_customKernelMXScaleBIsPacked = packed;
        }

        /// Declares both operands, for a caller that lays out A and B alike.
        void setCustomKernelMXScalesArePacked(bool packed)
        {
            m_customKernelMXScaleAIsPacked = packed;
            m_customKernelMXScaleBIsPacked = packed;
        }

        bool customKernelMXScaleAIsPacked() const
        {
            return m_customKernelMXScaleAIsPacked;
        }

        bool customKernelMXScaleBIsPacked() const
        {
            return m_customKernelMXScaleBIsPacked;
        }

        /// Extent of one scaling tile along the free dimension: M for A, N for
        /// B. 1 means one scale per row/column, the layout that predates 2D MX
        /// scaling. Never 0, so callers can divide by it unconditionally.
        size_t mxBlockFreeA() const
        {
            return m_mxBlockFreeA;
        }

        size_t mxBlockFreeB() const
        {
            return m_mxBlockFreeB;
        }

        /// Allocated elements excluding batch dimensions
        /// Used in assembly kernels to determine buffer limits, if batch dimes not
        /// packed
        size_t allocatedElementsNonBatchA() const
        {
            return m_allocatedElementsNonBatchA;
        }
        size_t allocatedElementsNonBatchB() const
        {
            return m_allocatedElementsNonBatchB;
        }
        size_t allocatedElementsNonBatchCompressed() const
        {
            return m_allocatedElementsNonBatchCompressed;
        }

        size_t flopsPerMac() const;
        size_t flopCount() const;

        TensorDescriptor const& a() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::A];
        }
        TensorDescriptor const& b() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::B];
        }
        TensorDescriptor const& c() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::C];
        }
        TensorDescriptor const& d() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::D];
        }
        TensorDescriptor const& e() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::E];
        }
        TensorDescriptor const& compressed() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::COMPRESSED];
        }
        TensorDescriptor const& metadata() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::METADATA];
        }
        TensorDescriptor const& bias() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::BIAS];
        }
        TensorDescriptor const& gateResidual() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::GATE_RESIDUAL];
        }
        TensorDescriptor const& scaleAlphaVec() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::SCALEALPHAVEC];
        }
        TensorDescriptor const& amaxd() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::AMAXD];
        }
        TensorOps const& aOps() const
        {
            return m_aOps;
        }
        TensorOps const& bOps() const
        {
            return m_bOps;
        }
        TensorOps const& cOps() const
        {
            return m_cOps;
        }
        TensorOps const& dOps() const
        {
            return m_dOps;
        }
        TensorDescriptor const& mxsa() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::MXSA];
        }
        TensorDescriptor const& mxsb() const
        {
            return m_tensors[ContractionProblemGemm::TENSOR::MXSB];
        }
        FreeIndices const& freeIndicesA() const
        {
            return m_freeIndicesA;
        }
        FreeIndices const& freeIndicesB() const
        {
            return m_freeIndicesB;
        }
        FreeIndices const& freeIndices() const
        {
            return m_freeIndices;
        }
        BatchIndices const& batchIndices() const
        {
            return m_batchIndices;
        }
        BoundIndices const& boundIndices() const
        {
            return m_boundIndices;
        }

        bool transposeC01() const
        {
            return m_transposeC01;
        };

        double beta() const
        {
            return m_beta;
        }

        std::string const& aNames() const
        {
            return m_names[ContractionProblemGemm::TENSOR::A];
        }
        std::string const& bNames() const
        {
            return m_names[ContractionProblemGemm::TENSOR::B];
        }
        std::string const& cNames() const
        {
            return m_names[ContractionProblemGemm::TENSOR::C];
        }
        std::string const& dNames() const
        {
            return m_names[ContractionProblemGemm::TENSOR::D];
        }
        std::string const& sumNames() const
        {
            return m_sumNames;
        }

        bool transA() const
        {
            return m_names[ContractionProblemGemm::TENSOR::A] == "lik";
        }
        bool transB() const
        {
            return m_names[ContractionProblemGemm::TENSOR::B] == "jlk";
        }

        std::string        operationName() const;
        std::string const& operationIdentifier() const
        {
            return m_operationIdentifier;
        }
        std::string operationDescription() const
        {
            return getOperationDescription();
        }

        size_t getNumTiles(SizeMapping const& sizeMapping, size_t gsu) const;
        size_t getItersPerTile(SizeMapping const& sizeMapping) const;
        size_t getAccumulation(Hardware const& hardware, SizeMapping const& sizeMapping, size_t gsu) const;

        void checkPersistentKernelEligibility(ContractionSolution const& solution,
                                              Hardware const&            hardware);

        bool getPersistentKernelEligibility() const
        {
            return m_eligibleForPK;
        }

        double arithmeticIntensity() const
        {
            return m_arithmeticIntensity;
        }

        virtual std::vector<ConstantDescriptor> const constants() const
        {
            std::vector<ConstantDescriptor> c = {{"alpha", m_alphaType}, {"beta", m_betaType}};

            size_t                   num    = getAdditionalArgNum(activationType());
            size_t                   numAll = getAdditionalArgNum(ActivationType::All);
            std::vector<std::string> s      = generateArgNameList(numAll, "activation");
            size_t                   i      = 0;
            if(m_activationComputeType == m_betaType)
            {
                for(i = 0; i < num; i++)
                    c.push_back({s[i], m_betaType});
            }
            else
            {
                for(i = 0; i < num; i++)
                    c.push_back({s[i], d().dataType()});
            }
            // Push the rest of the args even unused.
            for(; i < numAll; i++)
                c.push_back({s[i], rocisa::DataType::None});

            return c;
        }

        void updateProblem(FreeIndices const&  freeIndices,
                           BatchIndices const& batchIndices,
                           BoundIndices const& boundIndices,
                           double              beta,
                           size_t              workspaceSize);

        static ContractionProblemGemm
            createDefaultProblem(bool                           transA,
                                 bool                           transB,
                                 rocisa::DataType               typeA,
                                 rocisa::DataType               typeB,
                                 rocisa::DataType               typeC,
                                 rocisa::DataType               typeD,
                                 rocisa::DataType               typeAlpha,
                                 rocisa::DataType               typeBeta,
                                 rocisa::DataType               typeComputeInputA,
                                 rocisa::DataType               typeComputeInputB,
                                 rocisa::DataType               typeCompute,
                                 double                         alpha,
                                 double                         beta,
                                 bool                           useBias,
                                 bool                           useGradient,
                                 std::vector<rocisa::DataType>& biasDataTypeWhiteList,
                                 std::vector<int>&              biasSrcWhiteList,
                                 bool                           isGroupedGemm,
                                 size_t                         maxWorkspaceBytes,
                                 TensorOps const&               aOps,
                                 TensorOps const&               bOps,
                                 TensorOps const&               cOps,
                                 TensorOps const&               dOps,
                                 bool                                 useGateResidual = false,
                                 std::vector<rocisa::DataType> const& gateResidualDataTypeWhiteList
                                 = std::vector<rocisa::DataType>());

    private:
        TensorOps m_aOps;
        TensorOps m_bOps;
        TensorOps m_cOps;
        TensorOps m_dOps;

        std::string m_sumNames;
        std::string m_operationIdentifier;

        ContractionProblemParameters m_params;

        bool             m_cEqualsD                = false;
        bool             m_stridedBatched          = true;
        bool             m_groupedGemm             = false;
        int              m_groupedGemmCount        = std::numeric_limits<int>::max();
        bool             m_highPrecisionAccumulate = false;
        bool             m_deterministicMode       = false;
        bool             m_eligibleForPK           = true;
        bool             m_useGradient             = false;
        bool             m_useE                    = false;
        rocisa::DataType m_auxType                 = rocisa::DataType::None;
        bool             m_outputAmaxD             = false;
        bool             m_outputPeerD             = false;
        bool             m_swizzleTensorA          = false;
        bool             m_swizzleTensorB          = false;
        int              m_mxScaleFormat           = 0;
        FusedA2A         m_fusedA2A                = FusedA2A::Disabled;
        int64_t          m_fusedA2AExtent          = 0;
        bool             m_a2aStagingKeep          = false;
        int              m_useBias                 = 0;
        bool             m_useGateResidual         = false;
        rocisa::DataType m_gateType               = rocisa::DataType::None;
        std::string      m_useScaleAB              = "";
        bool             m_useScaleCD              = false;
        int              m_useScaleAlphaVec        = 0;
        int              m_scaleBlockSizeA         = 0;
        bool             m_scaleZeroPointA         = false;
        Int4Encoding     m_int4EncodingA           = Int4Encoding::Signed;
        ActivationType   m_activationType          = ActivationType::None;
        bool             m_activationNoGuard       = false;
        int              m_sparse                  = 0;
        int              m_metadataLayout          = 0;
        int              m_mxBlockA                = 0;
        int              m_mxBlockB                = 0;
        int              m_mxBlockFreeA            = 1;
        int              m_mxBlockFreeB            = 1;
        rocisa::DataType m_mxTypeA                 = rocisa::DataType::None;
        rocisa::DataType m_mxTypeB                 = rocisa::DataType::None;
        bool             m_customKernelMXScaleAIsPacked = false;
        bool             m_customKernelMXScaleBIsPacked = false;

        KernelLanguage    m_kernelLanguage    = KernelLanguage::Any;
        PerformanceMetric m_performanceMetric = PerformanceMetric::DeviceEfficiency;
        double            m_arithmeticIntensity;
        rocisa::DataType  m_alphaType
            = rocisa::DataType::None; // if not assigned, will follow d-type
        rocisa::DataType m_betaType = rocisa::DataType::None; // for bwd-compatible
        rocisa::DataType m_scaleAType
            = rocisa::DataType::None; // if not assigned, will follow alpha-type
        rocisa::DataType m_scaleBType
            = rocisa::DataType::None; // if not assigned, will follow alpha-type
        rocisa::DataType m_scaleCType
            = rocisa::DataType::None; // if not assigned, will follow beta-type
        rocisa::DataType m_scaleDType
            = rocisa::DataType::None; // if not assigned, will follow beta-type
        rocisa::DataType m_scaleAlphaVecType
            = rocisa::DataType::None; // if not assigned, will follow alpha-type
        rocisa::DataType m_activationComputeType = rocisa::DataType::None;

        ContractionProblemGemm::TENSOR m_biasSrc = ContractionProblemGemm::TENSOR::D;

        ScalarValue m_alphaRestriction = ScalarValue::Any; // restrictions on the alpha value used
        ScalarValue m_betaRestriction  = ScalarValue::Any; // restrictions on the beta value used

        FreeIndices  m_freeIndicesA; //< in same order as IndexAssignmentsA
        FreeIndices  m_freeIndicesB; //< in same order as IndexAssignmentsB
        FreeIndices  m_freeIndices;
        BatchIndices m_batchIndices;
        BoundIndices m_boundIndices;

        std::vector<size_t> m_freeSizesA;
        std::vector<size_t> m_freeSizesB;
        std::vector<size_t> m_batchSizes;
        std::vector<size_t> m_boundSizes;

        std::vector<size_t> m_problemSizes;
        std::vector<size_t> m_problemStrides;

        bool   m_transposeC01;
        double m_beta;

        size_t m_maxProblemSize = 1;

        size_t m_allocatedElementsNonBatchA;
        size_t m_allocatedElementsNonBatchB;
        size_t m_allocatedElementsNonBatchCompressed;

        void normalize();
        void normalizeSparse();
        void calcArithmeticIntensity();

        void consistencyCheck() const;

        void getIndexNames(std::string& aNames,
                           std::string& bNames,
                           std::string& cNames,
                           std::string& dNames,
                           std::string& sumNames) const;

        std::string getOperationIdentifier() const;
        std::string getOperationDescription() const;
        ContractionProblemGemm::BATCHMODE batch_Mode = ContractionProblemGemm::BATCHMODE::STRIDED;        
    };

    class ContractionProblemGroupedGemm : public ContractionProblem
    {
    public:
        ContractionProblemGroupedGemm()
            : ContractionProblem(0) {};
        std::vector<ContractionProblemGemm> gemms;

        // One launch runs one FAST_ACCUM variant, but the gemms may ask for different ones. Gives
        // all of them the one that meets every request: Default if all accept fast accumulation,
        // else FlipNegate, or DoubleStep once any gemm needs a uniform summation order. Call it
        // again after a gemm's FAST_ACCUM or uniform summation order changes.
        void shareFastAccum()
        {
            bool fast = true, uniform = false;
            for(const auto& gemm : gemms)
            {
                fast &= gemm.getParams().fastAccum();
                uniform |= gemm.getParams().uniformSummationOrder() != 0;
            }
            for(auto& gemm : gemms)
                gemm.setParams().setGroupWmmaHighPrecisionVariant(fast      ? WmmaHiPrec::Default
                                                                  : uniform ? WmmaHiPrec::DoubleStep
                                                                            : WmmaHiPrec::FlipNegate);
        }

        virtual std::string                 description() const
        {
            throw std::runtime_error("Get the information from gemms[idx].description() instead.");
        }
        virtual std::vector<ConstantDescriptor> const constants() const
        {
            throw std::runtime_error("Get the information from gemms[idx].constants() instead.");
        }
    };

    struct TENSILELITEHOST_EXPORT ContractionInputs : public ProblemInputs
    {
        ContractionInputs();
        virtual ~ContractionInputs();

        ContractionInputs(void const*          _a,
                          void const*          _b,
                          void const*          _c,
                          void*                _d,
                          void*                _e,
                          void const* const*   _batchA,
                          void const* const*   _batchB,
                          void const* const*   _batchC,
                          void* const*         _batchD,
                          void const*          _bias,
                          void const* const*   _batchBias,
                          void const*          _scaleA,
                          void const*          _scaleB,
                          void const*          _scaleC,
                          void const*          _scaleD,
                          void const*          _scaleAlphaVec,
                          void*                _ws,
                          void*                _Synchronizer,
                          unsigned char const* _metadata,
                          void const*          _compressed,
                          void const*          _mxsa,
                          void const*          _mxsb);

        ContractionInputs(void const*     _a,
                          void const*     _b,
                          void const*     _c,
                          void*           _d,
                          ConstantVariant _alpha,
                          ConstantVariant _beta);

        // TODO: Remove this
        void const* a     = nullptr;
        void const* b     = nullptr;
        void const* c     = nullptr;
        void*       d     = nullptr;
        void*       e     = nullptr;
        void*       amaxD = nullptr;
        // Second D buffer (OutputPeerD). `d` and `peerD` are the two buffers' batch 0, with or
        // without batch pointer arrays: the kernel gets the distance between them.
        void*       peerD = nullptr;

        void const* const* batchA    = nullptr;
        void const* const* batchB    = nullptr;
        void const* const* batchC    = nullptr;
        void* const*       batchD    = nullptr;
        void const* const* batchBias         = nullptr;
        void const* const* batchGateResidual = nullptr;

        void const* bias          = nullptr;
        void const* gateResidual  = nullptr;
        void const* scaleA        = nullptr;
        void const* scaleB        = nullptr;
        void const* scaleC        = nullptr;
        void const* scaleD        = nullptr;
        void const* scaleAlphaVec = nullptr;
        void const* scaleZeroA    = nullptr;
        void const* mxsa          = nullptr;
        void const* mxsb          = nullptr;

        unsigned char const* metadata   = nullptr;
        void const*          compressed = nullptr;

        int64_t batchOffsetA = 0;
        int64_t batchOffsetB = 0;
        int64_t batchOffsetC = 0;
        int64_t batchOffsetD = 0;

        // Constants
        ConstantVariant              alpha = static_cast<float>(0);
        ConstantVariant              beta  = static_cast<float>(0);
        std::vector<ConstantVariant> activationArgs;

        FusedA2APeerTable fusedA2APeers   = {};
        void*             fusedA2ACounter = nullptr;
        uint32_t          fusedA2AMyRank  = 0;
        uint32_t          fusedA2ADrain   = 0;
        void*             a2aBuf          = nullptr;

        // Workspace
        void* ws = nullptr;
        // Inter-workgroup flags. Which region this points at is decided by the
        // host once the solution is known: the Stream-K region for a Stream-K
        // solution, the GSU one otherwise. They never both need it in one
        // kernel, so one pointer is enough -- and this layout must not change,
        // because more than one ROCm library exports these symbols.
        void* Synchronizer = nullptr;

        std::vector<size_t> maxElements;
        size_t              workspaceSize;
        bool                gpu = false;
    };

    struct TENSILELITEHOST_EXPORT ContractionGroupedInputs : public ProblemInputs
    {
        std::vector<ContractionInputs> grouped;
        void*                          ws = nullptr;
    };

    // Deprecated: Legacy support for hipBLASLt
    template <typename A     = float,
              typename B     = A,
              typename C     = A,
              typename D     = C,
              typename Alpha = D,
              typename Beta  = D>
    struct TypedContractionInputs : ContractionInputs
    {
    };

    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                 stream,
                                         ContractionProblemGemm const& contraction);

    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                            stream,
                                         ContractionProblemGemm::FreeIndex const& free);
    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                             stream,
                                         ContractionProblemGemm::BatchIndex const& batch);
    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream&                             stream,
                                         ContractionProblemGemm::BoundIndex const& bound);

    TENSILELITEHOST_EXPORT std::istream& operator>>(std::istream&                      stream,
                                         ContractionProblemGemm::FreeIndex& free);
    TENSILELITEHOST_EXPORT std::istream& operator>>(std::istream&                       stream,
                                         ContractionProblemGemm::BatchIndex& batch);
    TENSILELITEHOST_EXPORT std::istream& operator>>(std::istream&                       stream,
                                         ContractionProblemGemm::BoundIndex& bound);

    /**
     * @}
     */
} // namespace TensileLite
