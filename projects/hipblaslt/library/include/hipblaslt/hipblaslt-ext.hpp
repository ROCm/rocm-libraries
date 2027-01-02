/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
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

/*! \file
 *  \brief hipblaslt-ext.hpp provides general matrix-matrix operations with
 *  C++ style flexible API to let user set attributes for solution selection.
 */

#pragma once
#include "hipblaslt/hipblaslt.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hipblaslt_ext
{
    class GemmInstance;
    class Gemm;
    class GroupedGemm;
    namespace detail
    {
        struct GemmInputsAccess;
        struct GemmEpilogueAccess;
    }

    using HipBufferDeleter = hipError_t (*)(void*);
    using HipBufferPtr     = std::unique_ptr<void, HipBufferDeleter>;

    /*! \ingroup types_module
     *  \brief This is an enumerated type used to specify the type of the GEMM problem in hipBLASLtExt APIs.
     */
    enum class GemmType
    {
        HIPBLASLT_GEMM         = 1,
        HIPBLASLT_GROUPED_GEMM = 2,
    };

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for the preference for GEMM problems.
     *
     * \details Controls workspace limits and algorithm-selection preferences.
     */
    class GemmPreference
    {
    public:
        HIPBLASLT_EXPORT GemmPreference();
        HIPBLASLT_EXPORT ~GemmPreference();

        HIPBLASLT_EXPORT                 GemmPreference(const GemmPreference& pref);
        HIPBLASLT_EXPORT GemmPreference& operator=(const GemmPreference& pref);

        HIPBLASLT_EXPORT                 GemmPreference(GemmPreference&& pref);
        HIPBLASLT_EXPORT GemmPreference& operator=(GemmPreference&& pref);

        /*! \ingroup library_module
         *  \brief This function sets the maximum workspace size.
         *
         *  @param[in]
         *  workspaceBytes  Set the maximum workspace size in bytes. algoGetHeuristic clamps
         *  values above ``UINT32_MAX`` (4 GiB - 1) to ``UINT32_MAX``.
         */
        HIPBLASLT_EXPORT void setMaxWorkspaceBytes(size_t workspaceBytes);

        /*! \ingroup library_module
         *  \brief Select the StreamK tile scheduling mode (hybrid SK3/SK4
         *  tile scheduling for StreamK=5 kernels).
         *
         *  \details
         *  Controls the Hybrid kernel's static or dynamic tile assignment, like
         *  ``HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT`` in the C API.
         *  The ``mode`` argument is one of ``hipblasLtStreamKTileSchedulingMode_t``:
         *
         *    - ``HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF`` (default) — SK3 static
         *      sub-path; when ``sm_count_target`` > 0 the library heuristic
         *      still runs per launch to pick SK4 when appropriate.
         *    - ``HIPBLASLT_STREAMK_TILE_SCHEDULING_ON``  — always request the SK4 dynamic sub-path when the chosen kernel supports it.
         *    - ``HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO`` — always delegate to the library heuristic per launch.
         *      Without ``sm_count_target`` > 0 the heuristic assumes other work may share the
         *      device and judges all CUs.
         *
         *  The mode is tri-state: a caller can use the SK3 static
         *  sub-path by default (``OFF``), force the SK4 dynamic sub-path (``ON``),
         *  or always defer to the library heuristic (``AUTO``)
         *  for the chosen kernel.
         *
         *  algoGetHeuristic() copies this mode to its GemmInstance for later support
         *  checks and initialization. For algorithm selection without a heuristic
         *  query, use GemmInstance::setStreamKTileSchedulingMode().
         *
         *  See ``hipblasLtSetSmCountTarget`` (non-ext) for the analogous
         *  cuBLAS-compatible hint on the number of compute units to target.
         *
         *  @param[in]
         *  mode  Tri-state mode selector. Other values select OFF.
         */
        HIPBLASLT_EXPORT void setStreamKTileSchedulingMode(hipblasLtStreamKTileSchedulingMode_t mode);

        /*! \ingroup library_module
         *  \brief Set uniform summation order mode for this Gemm. Defaults to ``-1``.
         *
         *  \details
         *  The mode is tri-state: a caller can use the uniform summation order (``1``),
         *  disable the uniform summation order (``0``), or set no preference (``-1``). With
         *  ``-1``, the order set on the descriptor applies, or the handle setting if the
         *  descriptor sets none. The mode applies to one query and does not change the descriptor.
         *
         *  See ``HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT``. When hipBLASLt
         *  is built without rocRoller, a routed Stream-K kernel is rejected only
         *  when this request is on and its grid does not divide the output tiles.
         *  A build with rocRoller honors the request on this API.
         */
        HIPBLASLT_EXPORT void setUniformSummationOrder(int32_t value);

        /*! \ingroup library_module
         *  \brief This function returns the maximum workspace size that was set.
         *
         *  \retval size_t Returns the set max workspace size.
         */
        HIPBLASLT_EXPORT const size_t getMaxWorkspaceBytes() const;

        /*! \ingroup library_module
         *  \brief Return the StreamK tile scheduling mode set via
         *  ``setStreamKTileSchedulingMode``. Defaults to
         *  ``HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF``.
         */
        HIPBLASLT_EXPORT hipblasLtStreamKTileSchedulingMode_t getStreamKTileSchedulingMode() const;

        /*! \ingroup library_module
         *  \brief Return the uniform-summation-order request set via
         *  ``setUniformSummationOrder``. Defaults to ``-1``.
         *
         *  \retval int32_t Returns the set uniform summation order mode.
         */
        HIPBLASLT_EXPORT int32_t getUniformSummationOrder() const;

    private:
        friend GemmInstance;
        class GemmPreferenceImpl;
        std::unique_ptr<GemmPreferenceImpl> pimpl;
    };

    [[deprecated("GemmPreferenceV2 is deprecated, use GemmPreference instead.")]]
    typedef GemmPreference GemmPreferenceV2;

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for the ProblemType for GEMM problems.
     *
     * \details This structure sets the problem type of a GEMM problem.
     */
    class GemmProblemType
    {
    private:
        friend Gemm;
        friend GroupedGemm;
        class GemmProblemTypeImpl;
        std::unique_ptr<GemmProblemTypeImpl> pimpl;

    public:
        HIPBLASLT_EXPORT GemmProblemType();
        HIPBLASLT_EXPORT GemmProblemType(hipblasOperation_t   opA,
                                         hipblasOperation_t   opB,
                                         hipDataType          typeA,
                                         hipDataType          typeB,
                                         hipDataType          typeC,
                                         hipDataType          typeD,
                                         hipblasComputeType_t typeCompute);
        HIPBLASLT_EXPORT ~GemmProblemType();

        HIPBLASLT_EXPORT                  GemmProblemType(const GemmProblemTypeImpl& impl);
        HIPBLASLT_EXPORT GemmProblemType& operator=(const GemmProblemTypeImpl& impl);
        HIPBLASLT_EXPORT                  GemmProblemType(const GemmProblemType& type);
        HIPBLASLT_EXPORT GemmProblemType& operator=(const GemmProblemType& type);

        HIPBLASLT_EXPORT                  GemmProblemType(GemmProblemType&& type);
        HIPBLASLT_EXPORT GemmProblemType& operator=(GemmProblemType&& type);

        HIPBLASLT_EXPORT void setOpA(hipblasOperation_t op); //!< Set the A matrix transpose.
        HIPBLASLT_EXPORT void setOpB(hipblasOperation_t op); //!< Set the B matrix transpose.
        HIPBLASLT_EXPORT void setTypeA(hipDataType type); //!< Set the A matrix data type.
        HIPBLASLT_EXPORT void setTypeB(hipDataType type); //!< Set the B matrix data type.
        HIPBLASLT_EXPORT void setTypeC(hipDataType type); //!< Set the C matrix data type.
        HIPBLASLT_EXPORT void setTypeD(hipDataType type); //!< Set the D matrix data type.
        HIPBLASLT_EXPORT void
            setTypeCompute(hipblasComputeType_t type); //!< Set the compute data type.
        //! Set the A matrix data order. setProblem returns HIPBLAS_STATUS_NOT_SUPPORTED for
        //! HIPBLASLT_ORDER_ROW.
        HIPBLASLT_EXPORT void setOrderA(hipblasLtOrder_t order);
        //! Set the B matrix data order. setProblem returns HIPBLAS_STATUS_NOT_SUPPORTED for
        //! HIPBLASLT_ORDER_ROW.
        HIPBLASLT_EXPORT void setOrderB(hipblasLtOrder_t order);
        //! Set the int4 encoding of A (C API: HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT).
        //! Throws std::invalid_argument for values outside hipblasLtInt4Encoding_t.
        HIPBLASLT_EXPORT void setInt4EncodingA(hipblasLtInt4Encoding_t encoding);

        HIPBLASLT_EXPORT hipblasOperation_t   getOpA() const; //!< The A matrix transpose.
        HIPBLASLT_EXPORT hipblasOperation_t   getOpB() const; //!< The B matrix transpose.
        HIPBLASLT_EXPORT hipDataType          getTypeA() const; //!< The A matrix data type.
        HIPBLASLT_EXPORT hipDataType          getTypeB() const; //!< The B matrix data type.
        HIPBLASLT_EXPORT hipDataType          getTypeC() const; //!< The C matrix data type.
        HIPBLASLT_EXPORT hipDataType          getTypeD() const; //!< The D matrix data type.
        HIPBLASLT_EXPORT hipblasComputeType_t getTypeCompute() const; //!< The compute data type.
        HIPBLASLT_EXPORT hipblasLtOrder_t     getOrderA() const; //!< The A matrix data order.
        HIPBLASLT_EXPORT hipblasLtOrder_t     getOrderB() const; //!< The B matrix data order.
        HIPBLASLT_EXPORT hipblasLtInt4Encoding_t
            getInt4EncodingA() const; //!< How the int4 weights in A are encoded.
    };

    [[deprecated("GemmProblemTypeV2 is deprecated, use GemmProblemType instead.")]]
    typedef GemmProblemType GemmProblemTypeV2;

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for the epilogue for GEMM problems.
     *
     * \details This class sets the epilogue of a GEMM problem.
     */
    class GemmEpilogue
    {
    public:
        HIPBLASLT_EXPORT GemmEpilogue();
        HIPBLASLT_EXPORT ~GemmEpilogue();

        HIPBLASLT_EXPORT               GemmEpilogue(const GemmEpilogue& epilogue);
        HIPBLASLT_EXPORT GemmEpilogue& operator=(const GemmEpilogue& epilogue);

        HIPBLASLT_EXPORT               GemmEpilogue(GemmEpilogue&& epilogue);
        HIPBLASLT_EXPORT GemmEpilogue& operator=(GemmEpilogue&& epilogue);

        HIPBLASLT_EXPORT void
            setMode(hipblasLtEpilogue_t mode); //!< Set the mode of the epilogue. Default is gemm.
        HIPBLASLT_EXPORT void setBiasDataType(
            hipDataType
                biasDataType); //!< Set the bias data type. Only works if the mode is set to bias-related epilogues.
        HIPBLASLT_EXPORT void setAuxDataType(
            hipDataType
                auxDataType); //!< Set the aux data type. Only works if the mode is set to aux-related epilogues.
        HIPBLASLT_EXPORT void setAuxLeadingDimension(
            int auxLeadingDimension); //!< Set the aux leading dimension. Only works if the mode is set to aux-related epilogues.
        HIPBLASLT_EXPORT void setAuxBatchStride(
            int auxBatchStride); //!< Set the aux batch stride. Only works if the mode is set to aux-related epilogues.
        HIPBLASLT_EXPORT void
            setScalingAType(hipblasLtMatmulMatrixScale_t
                                scalingAType); //!< Only works if DataTypeA = DataTypeB = FP8.
        HIPBLASLT_EXPORT void
            setScalingBType(hipblasLtMatmulMatrixScale_t
                                scalingBType); //!< Only works if DataTypeA = DataTypeB = FP8.
        HIPBLASLT_EXPORT void setAct0(float act0); //!< Set the first extra argument for the activation function.
        HIPBLASLT_EXPORT void setAct1(float act1); //!< Set the second extra argument for the activation function.

        HIPBLASLT_EXPORT hipblasLtEpilogue_t
                                     getMode() const; //!< The mode of the epilogue. Default is gemm.
        HIPBLASLT_EXPORT hipDataType getBiasDataType()
            const; //!< The bias data type. Only works if the mode is set to bias-related epilogues.
        HIPBLASLT_EXPORT hipDataType getAuxDataType()
            const; //!< The aux data type. Only works if the mode is set to aux-related epilogues.
        HIPBLASLT_EXPORT int getAuxLeadingDimension()
            const; //!< The aux leading dimension. Only works if the mode is set to aux-related epilogues.
        HIPBLASLT_EXPORT int getAuxBatchStride()
            const; //!< The aux batch stride. Only works if the mode is set to aux-related epilogues.
        HIPBLASLT_EXPORT hipblasLtMatmulMatrixScale_t getScalingAType()
            const; //!< 0 is scalar. 1 is vector. Only works if DataTypeA = DataTypeB = FP8.
        HIPBLASLT_EXPORT hipblasLtMatmulMatrixScale_t getScalingBType()
            const; //!< 0 is scalar. 1 is vector. Only works if DataTypeA = DataTypeB = FP8.
        HIPBLASLT_EXPORT float getAct0(); //!< First extra argument for the activation function.
        HIPBLASLT_EXPORT float getAct1(); //!< Second extra argument for the activation function.
    private:
        friend Gemm;
        friend GroupedGemm;
        friend detail::GemmEpilogueAccess; // library-internal read of the fields
        class GemmEpilogueImpl;
        std::unique_ptr<GemmEpilogueImpl> pimpl;
    };

    [[deprecated("GemmEpilogueV2 is deprecated, use GemmEpilogue instead.")]]
    typedef GemmEpilogue GemmEpilogueV2;

    struct GemmTuning
    {
    public:
        HIPBLASLT_EXPORT GemmTuning();
        HIPBLASLT_EXPORT ~GemmTuning();

        HIPBLASLT_EXPORT             GemmTuning(const GemmTuning& tuning);
        HIPBLASLT_EXPORT GemmTuning& operator=(const GemmTuning& tuning);

        HIPBLASLT_EXPORT             GemmTuning(GemmTuning&& tuning);
        HIPBLASLT_EXPORT GemmTuning& operator=(GemmTuning&& tuning);

        /**
         * Set splitK; 0 uses the solution default.
         * Device-scalar-alpha-capable kernels support at most 2047,
         * including in host/vector alpha mode.
         */
        HIPBLASLT_EXPORT void setSplitK(uint16_t splitK);
        HIPBLASLT_EXPORT void setWgm(
            int16_t
                wgm); //!< Set the value of workgroup mapping, 0 is off (use the workgroup mapping inside the solution).

        HIPBLASLT_EXPORT uint16_t getSplitK() const; //!< Value of splitK.
        HIPBLASLT_EXPORT int16_t  getWgm() const; //!< Value of workgroup mapping.
    private:
        friend GemmInstance;
        class GemmTuningImpl;
        std::unique_ptr<GemmTuningImpl> pimpl;
    };

    [[deprecated("GemmTuningV2 is deprecated, use GemmTuning instead.")]]
    typedef GemmTuning GemmTuningV2;

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for inputs for GEMM problems.
     *
     * \details This class sets the input pointers of a GEMM problem.
     */
    class GemmInputs
    {
    public:
        HIPBLASLT_EXPORT GemmInputs();
        HIPBLASLT_EXPORT ~GemmInputs();

        HIPBLASLT_EXPORT             GemmInputs(const GemmInputs& input);
        HIPBLASLT_EXPORT GemmInputs& operator=(const GemmInputs& input);

        HIPBLASLT_EXPORT             GemmInputs(GemmInputs&& input);
        HIPBLASLT_EXPORT GemmInputs& operator=(GemmInputs&& input);

        HIPBLASLT_EXPORT void setA(const void* a); //!< Set the A matrix input pointer.
        HIPBLASLT_EXPORT void setB(const void* b); //!< Set the B matrix input pointer.
        HIPBLASLT_EXPORT void setC(const void* c); //!< Set the C matrix input pointer.
        HIPBLASLT_EXPORT void setD(const void* d); //!< Set the D matrix input pointer.
        HIPBLASLT_EXPORT void setAlpha(const void* alpha); //!< Set the alpha value.
        HIPBLASLT_EXPORT void setBeta(const void* beta); //!< Set the beta value.
        HIPBLASLT_EXPORT void setBias(const void* bias); //!< Set the bias input pointer.
        HIPBLASLT_EXPORT void setScaleA(const void* scaleA); //!< Set the scale A input pointer.
        HIPBLASLT_EXPORT void setScaleB(const void* scaleB); //!< Set the scale B input pointer.
        HIPBLASLT_EXPORT void setScaleC(const void* scaleC); //!< Set the scale C input pointer.
        HIPBLASLT_EXPORT void setScaleD(const void* scaleD); //!< Set the scale D input pointer.
        HIPBLASLT_EXPORT void
            setScaleAux(const void* scaleAux); //!< Not supported; setProblem refuses non-NULL.
        /// Select device vector alpha, replacing any device scalar alpha setting.
        /// Pass nullptr to use the host alpha supplied to setAlpha().
        HIPBLASLT_EXPORT void setScaleAlphaVec(const void* scaleAlphaVec);
        /// Select a single device-resident FP32 alpha for all output elements and batches.
        /// The value replaces setAlpha(); a host alpha pointer is not required or read.
        /// Requires a compatible device-scalar-alpha kernel. In GroupedGemm, all
        /// problems must select scalar alpha; pointers and values may differ per GEMM.
        /// Device-user-args execution supports GSU=1, without a separate conversion kernel.
        /// The pointer must be non-null and remain valid until execution completes.
        /// This replaces any setScaleAlphaVec() setting. Use setScaleAlphaVec(nullptr)
        /// to return to host alpha. Beta remains host-resident.
        HIPBLASLT_EXPORT void setScaleAlphaScalar(const void* scaleAlphaScalar);
        HIPBLASLT_EXPORT void setAux(const void* aux); //!< Set the aux input pointer.
        HIPBLASLT_EXPORT void setAmaxD(const void* amaxD); //!< Set the AmaxD input pointer.

        HIPBLASLT_EXPORT const void* getA() const; //!< The A matrix input pointer.
        HIPBLASLT_EXPORT const void* getB() const; //!< The B matrix input pointer.
        HIPBLASLT_EXPORT const void* getC() const; //!< The C matrix input pointer.
        HIPBLASLT_EXPORT const void* getD() const; //!< The D matrix input pointer.
        HIPBLASLT_EXPORT const void* getAlpha() const; //!< The alpha value.
        HIPBLASLT_EXPORT const void* getBeta() const; //!< The beta value.
        HIPBLASLT_EXPORT const void* getBias() const; //!< The bias input pointer.
        HIPBLASLT_EXPORT const void* getScaleA() const; //!< The scale A input pointer.
        HIPBLASLT_EXPORT const void* getScaleB() const; //!< The scale B input pointer.
        HIPBLASLT_EXPORT const void* getScaleC() const; //!< The scale C input pointer.
        HIPBLASLT_EXPORT const void* getScaleD() const; //!< The scale D input pointer.
        HIPBLASLT_EXPORT const void* getScaleAux() const; //!< The scale aux input pointer.
        HIPBLASLT_EXPORT const void*
            getScaleAlphaVec() const; //!< The vector alpha pointer, or nullptr in scalar mode.
        HIPBLASLT_EXPORT const void*
            getScaleAlphaScalar() const; //!< The device scalar alpha pointer, or nullptr otherwise.
        HIPBLASLT_EXPORT const void* getAux() const; //!< The aux input pointer.
        HIPBLASLT_EXPORT const void* getAmaxD() const; //!< The AmaxD input pointer.

    private:
        friend Gemm;
        friend GroupedGemm;
        friend detail::GemmInputsAccess; // library-internal fields without a public setter
        class GemmInputsImpl;
        std::unique_ptr<GemmInputsImpl> pimpl;
    };

    [[deprecated("GemmInputsV2 is deprecated, use GemmInputs instead.")]]
    typedef GemmInputs GemmInputsV2;

    /*! \ingroup types_module
     *  \brief hipblasLt extension GPU inputs for gemm problems.
     *
     * \details This structure sets the input gpu pointers of a gemm problem.
     * Only supports solutions loading arguments from global memory.
     */

    struct UserArguments
    {
        uint32_t m; //!< size m
        uint32_t n; //!< size n
        uint32_t batch; //!< size batch
        uint32_t k; //!< size k
        void*    d; //!< The d matrix input pointer.
        void*    c; //!< The c matrix input pointer.
        void*    a; //!< The a matrix input pointer.
        void*    b; //!< The b matrix input pointer.
        uint32_t strideD1; //!< The d leading dimension.
        uint32_t strideD2; //!< The d batch stride
        uint32_t strideC1; //!< The c leading dimension.
        uint32_t strideC2; //!< The c batch stride
        uint32_t strideA1; //!< The a leading dimension.
        uint32_t strideA2; //!< The a batch stride
        uint32_t strideB1; //!< The b leading dimension.
        uint32_t strideB2; //!< The b batch stride
        int8_t   alpha[16]; //!< The alpha value.
        int8_t   beta[16]; //!< The beta value.
        // Epilogue inputs
        void* scaleA; //!< The scaleA input pointer.
        void* scaleB; //!< The scaleB input pointer.
        void* scaleC; //!< The scaleC input pointer.
        void* scaleD; //!< The scaleD input pointer.
        void* scaleAlphaVec; //!< The scaleAlpha vector input pointer.
        void* bias; //!< The bias input pointer.
        int   biasType; //!< The bias datatype. Only works if mode is set to bias related epilogues.
        uint32_t reserved;
        void*    e; //!< The aux input pointer. Only works if mode is set to aux related epilogues.
        uint32_t
            strideE1; //!< The aux leading dimension. Only works if mode is set to aux related epilogues.
        uint32_t
            strideE2; //!< The aux batch stride. Only works if mode is set to aux related epilogues.
        float act0; //!< The activation value 1. Some activations might use it.
        float act1; //!< The activation value 2.
        int   activationType; //!< The activation type.  Only works if mode is set to activation related epilogues.
    } __attribute__((packed));

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for an instance of a GEMM problem.
     */
    class GemmInstance
    {
    public:
        HIPBLASLT_EXPORT virtual ~GemmInstance(){};
        GemmInstance(const GemmInstance& rhs)                             = delete;
        GemmInstance&                  operator=(const GemmInstance& rhs) = delete;
        HIPBLASLT_EXPORT               GemmInstance(GemmInstance&& rhs) noexcept;
        HIPBLASLT_EXPORT GemmInstance& operator=(GemmInstance&& rhs) noexcept;

        /*! \ingroup library_module
         *  \brief Set the StreamK tile scheduling mode for this GEMM instance.
         *
         *  Applies to subsequent isAlgoSupported() and initialize() calls, including
         *  problems supplied through the sizes-and-strides setProblem() overloads.
         *  The setting persists across setProblem() calls. An algoGetHeuristic()
         *  call replaces it with the mode from its GemmPreference.
         *  Without either setting, the problem retains its descriptor or library default.
         *  Changing the mode does not change an already initialized launch; check
         *  support and initialize again before running with the new mode.
         *
         *  @param[in] mode OFF, ON, or AUTO from hipblasLtStreamKTileSchedulingMode_t.
         *  \throws std::invalid_argument for any other value; the setting is unchanged.
         */
        HIPBLASLT_EXPORT void
            setStreamKTileSchedulingMode(hipblasLtStreamKTileSchedulingMode_t mode);

        /*! \ingroup library_module
        *  \brief Retrieve the possible algorithms.
        *
        *  \details
        *  This function retrieves the possible algorithms for the matrix multiply
        * operation hipblasLtMatmul() function with the given data and compute type.
        * The output is placed in ``heuristicResult`` in order of increasing
        * estimated compute time.
        *
        *  @param[in]
        *  requestedAlgoCount  The number of requested algorithms.
        *  @param[in]
        *  pref hipBLASLt extension preference for GEMM problems.
        *  @param[out]
        *  heuristicResults    The algorithm heuristic vector.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the query was successful.
        * heuristicResults can hold fewer than requestedAlgoCount results, and is empty when
        * no solution is found. \retval HIPBLAS_STATUS_NOT_SUPPORTED
        * If no heuristic function is available for the current configuration.
        * \retval HIPBLAS_STATUS_INVALID_VALUE If no problem has been set on this object,
        * requestedAlgoCount is less than 1, or the solution library could not be loaded.
        */
        HIPBLASLT_EXPORT
        hipblasStatus_t
            algoGetHeuristic(const int                                      requestedAlgoCount,
                             const GemmPreference&                          pref,
                             std::vector<hipblasLtMatmulHeuristicResult_t>& heuristicResults);

        /*! \ingroup library_module
        *  \brief Check whether the algorithm supports the problem (for the hipBLASLt extension API).
        *
        *  \details
        *  This function updates the problem saved inside the algorithm if the problem is
        * supported. The required ``workspaceSizeInBytes`` is also returned.
        *
        *  @param[in]
        *  algo The algorithm heuristic.
        *  @param[out]
        *  workspaceSizeInBytes Returns the required workspace size.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the query was successful. The problem is
        * supported by the algorithm.
        *  \retval HIPBLAS_STATUS_INVALID_VALUE     The problem is not supported.
        */
        HIPBLASLT_EXPORT
        hipblasStatus_t isAlgoSupported(hipblasLtMatmulAlgo_t& algo, size_t& workspaceSizeInBytes);

        /*! \ingroup library_module
        *  \brief Check whether the algorithm supports the problem (for the hipBLASLt extension API).
        *
        *  \details
        *  This function updates the problem saved inside the algorithm if the problem is
        * supported. The required ``workspaceSizeInBytes`` is also returned.
        *
        *  @param[in]
        *  algo The algorithm heuristic.
        *  @param[in]
        *  tuning The tuning parameters.
        *  @param[out]
        *  workspaceSizeInBytes Returns the required workspace size.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the query was successful. The problem is
        * supported by the algorithm.
        * \retval HIPBLAS_STATUS_INVALID_VALUE     The problem is not supported.
        */
        HIPBLASLT_EXPORT
        hipblasStatus_t isAlgoSupported(hipblasLtMatmulAlgo_t& algo,
                                        GemmTuning&            tuning,
                                        size_t&                workspaceSizeInBytes);

        /*! \ingroup library_module
         *  \brief This function sets the maximum workspace size.
         *
         *  @param[in]
         *  workspaceBytes  Sets the maximum workspace size in bytes. initialize clamps
         *  values above ``UINT32_MAX`` (4 GiB - 1) to ``UINT32_MAX``.
         */
        HIPBLASLT_EXPORT void setMaxWorkspaceBytes(size_t workspaceBytes);

        /*! \ingroup library_module
         *  \brief This function returns the maximum workspace size that was set.
         *
         *  \retval size_t Returns the maximum workspace size that was set.
         */
        HIPBLASLT_EXPORT const size_t getMaxWorkspaceBytes() const;

        /*! \ingroup library_module
        *  \brief Create kernel arguments from a given hipblaslt_ext::GemmInstance.
        *
        *  \details
        *  This function creates kernel arguments from a given hipblaslt_ext::GemmInstance,
        *  then saves the arguments inside the instance.
        *
        *  @param[in]
        *  algo                    Handle for the matrix multiplication algorithm to be
        * used. See hipblasLtMatmulAlgo_t in hipblaslt.h. When NULL, an implicit heuristics query
        * with default search preferences will be performed to determine the actual
        * algorithm to use.
        *  @param[in]
        *  workspace               Pointer to the workspace buffer allocated in the GPU
        * memory. The pointer must be 16B aligned (that is, the lowest 4 bits of the address must
        * be 0). When the instance can run concurrently with other GEMMs on the same handle,
        * the buffer holds at least the workspace size reported for algo, which includes the
        * split-K flags, and is not used by another GEMM running at the same time.
        *  @param[in]
        *  useUserArgs                Use user args. This does not affect standard GEMM.
        * (This parameter might be deprecated in the future.)
        *  @param[in]
        *  stream                  The HIP stream the instance runs on. Stream-K kernels
        * select their flags by this stream, so an instance that can run concurrently with
        * other GEMMs on the same handle should be run on this stream. See hipblasLtHandle_t
        * in hipblaslt.h. (This parameter might be deprecated in the future.)
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_INVALID_VALUE If the gemm_count = 0 or
        * workspace is null but workspaceBytes is greater than zero.
        * Note that workspaceBytes should be set with setMaxWorkspaceBytes.
        */
        HIPBLASLT_EXPORT
        hipblasStatus_t initialize(const hipblasLtMatmulAlgo_t& algo,
                                   void*                        workspace,
                                   bool                         useUserArgs = true,
                                   hipStream_t                  stream      = 0);

        /*! \ingroup library_module
        *  \brief Create kernel arguments from a given hipblaslt_ext::GemmInstance.
        *
        *  \details
        *  This function creates kernel arguments from a given hipblaslt_ext::GemmInstance,
        *  then saves the arguments inside the instance.
        *
        *  @param[in]
        *  algo                    Handle for matrix multiplication algorithm to be
        * used. See hipblasLtMatmulAlgo_t in hipblaslt.h. When NULL, an implicit heuristics query
        * with default search preferences will be performed to determine the actual
        * algorithm to use.
        *  @param[in]
        *  tuning                  Structure with user tuning parameters. Note that not every algorithm
        * supports user tuning parameters. Will return HIPBLAS_STATUS_INVALID_VALUE if not supported.
        *  @param[in]
        *  workspace               Pointer to the workspace buffer allocated in the GPU
        * memory. Pointer must be 16B aligned (that is, the lowest 4 bits of the address must
        * be 0). When the instance can run concurrently with other GEMMs on the same handle,
        * the buffer holds at least the workspace size reported for algo, which includes the
        * split-K flags, and is not used by another GEMM running at the same time.
        *  @param[in]
        *  useUserArgs                Use user args. This does not affect standard GEMM.
        * (This parameter might be deprecated in the future.)
        *  @param[in]
        *  stream                  The HIP stream the instance runs on. Stream-K kernels
        * select their flags by this stream, so an instance that can run concurrently with
        * other GEMMs on the same handle should be run on this stream. See hipblasLtHandle_t
        * in hipblaslt.h. (This parameter might be deprecated in the future.)
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_INVALID_VALUE If the gemm_count = 0 or
        * workspace is null but workspaceBytes is greater than zero.
        * Note that workspaceBytes should be set with setMaxWorkspaceBytes.
        */
        HIPBLASLT_EXPORT
        hipblasStatus_t initialize(const hipblasLtMatmulAlgo_t& algo,
                                   GemmTuning&                  tuning,
                                   void*                        workspace,
                                   bool                         useUserArgs = true,
                                   hipStream_t                  stream      = 0);

        /*! \ingroup library_module
        *  \brief Execute the kernel arguments stored inside hipblaslt_ext::GemmInstance.
        *
        *  @param[in]
        *  stream                  The HIP stream where all the GPU work will take place.
        *  @param[in]
        *  start                   The HIP event which will record the start of the kernel.
        *  @param[in]
        *  stop                    The HIP event which will record the end of the submitted kernel.
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully.
        */
        HIPBLASLT_EXPORT
        hipblasStatus_t
            run(hipStream_t stream, hipEvent_t start = nullptr, hipEvent_t stop = nullptr);

        HIPBLASLT_EXPORT GemmType getGemmType();
        HIPBLASLT_EXPORT size_t   getGemmCount();

        HIPBLASLT_EXPORT std::string getSolutionName();
        HIPBLASLT_EXPORT std::string getKernelName();

    protected:
        /*! \ingroup library_module
        *  \brief Constructor of GemmInstance.
        */
        HIPBLASLT_EXPORT explicit GemmInstance(hipblasLtHandle_t handle, GemmType type);

        GemmType m_gemm_type;
        size_t   m_gemm_count = 0;

        std::vector<GemmProblemType> m_problem_types;

        hipblasLtHandle_t     m_handle;
        std::shared_ptr<void> m_data;

        size_t  m_workspace_bytes        = 0;
        int32_t m_streamk_tile_scheduling_mode = -1;
        int32_t m_uniform_summation_order = -1;
        /* Emulation workspace required by fp64EmulatedGemm for this problem.
         * Set by setProblem(); augmented into algoGetHeuristic / isAlgoSupported
         * results so callers allocate the right workspace without internal
         * per-call hipMalloc.                                                  */
        size_t  m_emul_workspace_bytes   = 0;
    };

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for a GEMM instance.
     *
     * \details The instance can be used to create arguments to compute the matrix
     * multiplication of matrices A and B to produce the output matrix D, according
     * to the following operation: \p D = \p alpha*( \p A *\p B) + \p beta*( \p C ),
     * where \p A, \p B, and \p C are input matrices, and \p alpha and \p beta are
     * input scalars.
     */
    class Gemm : public GemmInstance
    {
    public:
        /*! \ingroup library_module
        *  \brief Constructor
        *
        *  \details
        *  This constructor sets up the problem from hipBLASLt structures. For more information
        * about the structures, see hipblasLtMatmul.
        *
        *  @param[in]
        *  handle                     The handle from hipBLASLt.
        *  @param[in]
        *  opA,opB                    The transpose type of matrices A and B.
        *  @param[in]
        *  typeA,typeB,typeC,typeD    The data type of matrices A, B, C, and D.
        *  @param[in]
        *  typeCompute                The compute type of the GEMM problem.
        */
        HIPBLASLT_EXPORT explicit Gemm(hipblasLtHandle_t    handle,
                                       hipblasOperation_t   opA,
                                       hipblasOperation_t   opB,
                                       hipDataType          typeA,
                                       hipDataType          typeB,
                                       hipDataType          typeC,
                                       hipDataType          typeD,
                                       hipblasComputeType_t typeCompute);

        /*! \ingroup library_module
        *  \brief Constructor that sets the GEMM problem from hipBLASLt structures
        *
        *  \details
        *  This constructor sets up the problem from hipBLASLt structures. For more information
        * about the structures, see hipblasLtMatmul.
        *
        *  @param[in]
        *  handle                  The handle from hipBLASLt.
        *  @param[in]
        *  matmul_descr              Handle to a previously created matrix multiplication
        * descriptor of type \ref hipblasLtMatmulDesc_t.
        *  @param[in]
        *  alpha,beta              Pointers to the scalars used in the multiplication.
        *  @param[in]
        *  matA,matB,matC,matD Handles to the previously created matrix layout
        * descriptors of type \ref hipblasLtMatrixLayout_t.
        *  @param[in]
        *  A,B,C                   Pointers to the GPU memory associated with the
        * corresponding descriptors \p matA, \p matB, and \p matC.
        *  @param[out]
        *  D                       Pointer to the GPU memory associated with the
        * descriptor \p matD.
        */
        HIPBLASLT_EXPORT explicit Gemm(hipblasLtHandle_t       handle,
                                       hipblasLtMatmulDesc_t   matmul_descr,
                                       const void*             alpha,
                                       const void*             A,
                                       hipblasLtMatrixLayout_t matA,
                                       const void*             B,
                                       hipblasLtMatrixLayout_t matB,
                                       const void*             beta,
                                       const void*             C,
                                       hipblasLtMatrixLayout_t matC,
                                       void*                   D,
                                       hipblasLtMatrixLayout_t matD);

        Gemm(const Gemm&) = delete;
        HIPBLASLT_EXPORT       Gemm(Gemm&&) noexcept;
        Gemm&                  operator=(const Gemm&) = delete;
        HIPBLASLT_EXPORT Gemm& operator=(Gemm&&) noexcept;

        /*! \ingroup library_module
        *  \brief Sets up a GEMM problem.
        *
        *  \details
        *  This function sets up the problem using ``m``, ``n``, ``k``, and ``batch_count``. It uses the problem type variables
        *  from the constructor.
        *
        *  @param[in]
        *  m,n,k                      The problem size.
        *  @param[in]
        *  batch_count                The batch count.
        *  @param[in]
        *  epilogue                   The class that controls the epilogue.
        *  @param[in]
        *  inputs                     The inputs of the problem.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
        * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
        * the configured operation cannot be run using the selected device. \retval
        * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
        * selected device doesn't support the configured operation. \retval
        * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
        * conflict, or in an impossible configuration.
        *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
        * initialized.
        *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If m, n, or k is 2^32 or more, or, for a
        * batch_count above 1, a batch stride this function derives from them (m * k for A, for
        * example) is 2^32 elements or more. See \ref hipblasLtMatrixLayoutAttribute_t.
        */
        HIPBLASLT_EXPORT hipblasStatus_t setProblem(int64_t       m,
                                                    int64_t       n,
                                                    int64_t       k,
                                                    int64_t       batch_count,
                                                    GemmEpilogue& epilogue,
                                                    GemmInputs&   inputs);

        /*! \ingroup library_module
        *  \brief Sets up a GEMM problem.
        *
        *  \details
        *  This function sets up the problem using ``m``, ``n``, ``k``, and ``batch_count``. It uses a larger collection of problem type variables
        *  from the constructor.
        *
        *  @param[in]
        *  m,n,k                            The problem size.
        *  @param[in]
        *  batch_count                      The batch count.
        *  @param[in]
        *  lda,ldb,ldc,ldd                  The leading dimensions of the matrix.
        *  @param[in]
        *  strideA,strideB,strideC,strideD  The batch stride of the matrix.
        *  @param[in]
        *  epilogue                         The structure that controls the epilogue.
        *  @param[in]
        *  inputs                           The inputs of the problem.
        *  @param[in]
        *  problemtype                      The structure that sets the problem type of a GEMM problem.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
        * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
        * the configured operation cannot be run using the selected device. \retval
        * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
        * selected device doesn't support the configured operation. \retval
        * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
        * conflict, or in an impossible configuration.
        *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
        * initialized.
        *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If m, n, k, or a leading dimension is 2^32
        * or more, or, for a batch_count above 1, a batch stride is 2^32 elements or more. See
        * \ref hipblasLtMatrixLayoutAttribute_t.
        */
        HIPBLASLT_EXPORT hipblasStatus_t setProblem(int64_t          m,
                                                    int64_t          n,
                                                    int64_t          k,
                                                    int64_t          batch_count,
                                                    int64_t          lda,
                                                    int64_t          ldb,
                                                    int64_t          ldc,
                                                    int64_t          ldd,
                                                    int64_t          strideA,
                                                    int64_t          strideB,
                                                    int64_t          strideC,
                                                    int64_t          strideD,
                                                    GemmEpilogue&    epilogue,
                                                    GemmInputs&      inputs,
                                                    GemmProblemType& problemtype);

        /*! \ingroup library_module
        *  \brief Sets up a GEMM problem from the hipBLASLt structures.
        *
        *  \details
        *  This function sets up the GEMM problem using the hipBLASLt structures. For more information
        * about the structures, see hipblasLtMatmul.
        *
        *  @param[in]
        *  matmul_descr              Handle to a previously created matrix multiplication
        * descriptor of type \ref hipblasLtMatmulDesc_t.
        *  @param[in]
        *  alpha,beta              Pointers to the scalars used in the multiplication.
        *  @param[in]
        *  matA,matB,matC,matD Handles to the previously created matrix layout
        * descriptors of type \ref hipblasLtMatrixLayout_t.
        *  @param[in]
        *  A,B,C                   Pointers to the GPU memory associated with the
        * corresponding descriptors \p matA, \p matB, and \p matC.
        *  @param[out]
        *  D                       Pointer to the GPU memory associated with the
        * descriptor \p matD.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
        * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
        * the configured operation cannot be run using the selected device. \retval
        * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
        * selected device doesn't support the configured operation. \retval
        * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
        * conflict, or in an impossible configuration.
        *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
        * initialized.
        *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If a size or leading dimension in the
        * layouts, or, for a batch count above 1, a batch stride, is 2^32 elements or more. See
        * \ref hipblasLtMatrixLayoutAttribute_t.
        */
        HIPBLASLT_EXPORT hipblasStatus_t setProblem(hipblasLtMatmulDesc_t   matmul_descr,
                                                    const void*             alpha,
                                                    const void*             A,
                                                    hipblasLtMatrixLayout_t matA,
                                                    const void*             B,
                                                    hipblasLtMatrixLayout_t matB,
                                                    const void*             beta,
                                                    const void*             C,
                                                    hipblasLtMatrixLayout_t matC,
                                                    void*                   D,
                                                    hipblasLtMatrixLayout_t matD);

        HIPBLASLT_EXPORT GemmProblemType getProblemTypes();
    };

    /*! \ingroup types_module
     *  \brief hipBLASLt extension for a grouped GEMM instance.
     *
     * \details The instance can be used to create arguments to compute the matrix
     * multiplication of matrices ``A`` and ``B`` to produce the output matrix ``D``, according
     * to the following operation: \p D = \p alpha*( \p A *\p B) + \p beta*( \p C ),
     * where \p A, \p B, and \p C are input matrices, and \p alpha and \p beta are
     * input scalars.
     */
    class GroupedGemm : public GemmInstance
    {
    public:
        /*! \ingroup library_module
        *  \brief Constructor
        *
        *  \details
        *  This function sets up the grouped GEMM problem from hipBLASLt structures. For more information
        * about the structures, see hipblasLtMatmul.
        *
        *  @param[in]
        *  handle                     The handle from hipBLASLt.
        *  @param[in]
        *  opA,opB                    The transpose type of matrices A and B.
        *  @param[in]
        *  typeA,typeB,typeC,typeD    The data type of matrices A, B, C, and D.
        *  @param[in]
        *  typeCompute                The compute type of the GEMM problem.
        */
        HIPBLASLT_EXPORT explicit GroupedGemm(hipblasLtHandle_t    handle,
                                              hipblasOperation_t   opA,
                                              hipblasOperation_t   opB,
                                              hipDataType          typeA,
                                              hipDataType          typeB,
                                              hipDataType          typeC,
                                              hipDataType          typeD,
                                              hipblasComputeType_t typeCompute);
        GroupedGemm(const GroupedGemm&) = delete;
        HIPBLASLT_EXPORT              GroupedGemm(GroupedGemm&&) noexcept;
        GroupedGemm&                  operator=(const GroupedGemm&) = delete;
        HIPBLASLT_EXPORT GroupedGemm& operator=(GroupedGemm&&) noexcept;

        /*! \ingroup library_module
        *  \brief Constructor that sets up the grouped GEMM problem using hipBLASLt structures.
        *
        *  \details
        *  This constructor sets up the grouped GEMM problem from hipBLASLt structures. For more information
        * about the structures, see hipblasLtMatmul.
        *
        *  @param[in]
        *  handle                  The handle from hipBLASLt.
        *  @param[in]
        *  matmul_descr              Vectors of handles to a previously created matrix
        * multiplication descriptor of type \ref hipblasLtMatmulDesc_t.
        *  @param[in]
        *  alpha,beta              Vectors of type float used in the multiplication.
        *  @param[in]
        *  matA,matB,matC,matD Vectors of handles to the previously created matrix
        * layout descriptors of type \ref hipblasLtMatrixLayout_t.
        *  @param[in]
        *  A,B,C                   Vectors of pointers to the GPU memory associated
        * with the corresponding descriptors \p matA, \p matB, and \p matC .
        *  @param[out]
        *  D                       Vector of pointers to the GPU memory associated with
        * the descriptor \p matD.
        */
        HIPBLASLT_EXPORT explicit GroupedGemm(hipblasLtHandle_t                     handle,
                                              std::vector<hipblasLtMatmulDesc_t>&   matmul_descr,
                                              std::vector<void*>&                   alpha,
                                              std::vector<void*>&                   A,
                                              std::vector<hipblasLtMatrixLayout_t>& matA,
                                              std::vector<void*>&                   B,
                                              std::vector<hipblasLtMatrixLayout_t>& matB,
                                              std::vector<void*>&                   beta,
                                              std::vector<void*>&                   C,
                                              std::vector<hipblasLtMatrixLayout_t>& matC,
                                              std::vector<void*>&                   D,
                                              std::vector<hipblasLtMatrixLayout_t>& matD);

        /*! \ingroup library_module
        *  \brief Sets up a GEMM problem.
        *
        *  \details
        *  This function sets up the problem using ``m``, ``n``, ``k``, and ``batch_count``. It uses the problem type variables
        *  from the constructor.
        *
        *  @param[in]
        *  m,n,k                      The problem size vector.
        *  @param[in]
        *  batch_count                The batch count vector.
        *  @param[in]
        *  epilogue                   The structure vector that controls the epilogue.
        *  @param[in]
        *  inputs                     The inputs vector of the problem.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
        * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
        * the configured operation cannot be run using the selected device. \retval
        * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
        * selected device doesn't support the configured operation. \retval
        * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
        * conflict, or in an impossible configuration.
        *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
        * initialized.
        *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If, in any problem, m, n, or k is 2^32 or
        * more, or, for a batch_count above 1, a batch stride this function derives from them
        * (m * k for A, for example) is 2^32 elements or more. See
        * \ref hipblasLtMatrixLayoutAttribute_t.
        */
        HIPBLASLT_EXPORT hipblasStatus_t setProblem(std::vector<int64_t>&      m,
                                                    std::vector<int64_t>&      n,
                                                    std::vector<int64_t>&      k,
                                                    std::vector<int64_t>&      batch_count,
                                                    std::vector<GemmEpilogue>& epilogue,
                                                    std::vector<GemmInputs>&   inputs);

        /*! \ingroup library_module
        *  \brief Sets up a GEMM problem.
        *
        *  \details
        *  This function sets up the problem using ``m``, ``n``, ``k``, and ``batch_count``. It uses the problem type variables
        *  from the constructor.
        *
        *  @param[in]
        *  m,n,k                            The problem size vector.
        *  @param[in]
        *  batch_count                      The batch count vector.
        *  @param[in]
        *  lda,ldb,ldc,ldd                  The leading dimensions vector of the matrix.
        *  @param[in]
        *  strideA,strideB,strideC,strideD  The batch stride vector of the matrix.
        *  @param[in]
        *  epilogue                         The structure vector that controls the epilogue.
        *  @param[in]
        *  inputs                           The inputs vector of the problem.
        *  @param[in]
        *  problemtype                      The structure that sets the problem type
        * of a GEMM problem.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
        * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
        * the configured operation cannot be run using the selected device. \retval
        * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
        * selected device doesn't support the configured operation. \retval
        * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
        * conflict, or in an impossible configuration.
        *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
        * initialized.
        *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If, in any problem, m, n, k, or a leading
        * dimension is 2^32 or more, or, for a batch_count above 1, a batch stride is 2^32
        * elements or more. See \ref hipblasLtMatrixLayoutAttribute_t.
        */
        HIPBLASLT_EXPORT hipblasStatus_t setProblem(std::vector<int64_t>&      m,
                                                    std::vector<int64_t>&      n,
                                                    std::vector<int64_t>&      k,
                                                    std::vector<int64_t>&      batch_count,
                                                    std::vector<int64_t>&      lda,
                                                    std::vector<int64_t>&      ldb,
                                                    std::vector<int64_t>&      ldc,
                                                    std::vector<int64_t>&      ldd,
                                                    std::vector<int64_t>&      strideA,
                                                    std::vector<int64_t>&      strideB,
                                                    std::vector<int64_t>&      strideC,
                                                    std::vector<int64_t>&      strideD,
                                                    std::vector<GemmEpilogue>& epilogue,
                                                    std::vector<GemmInputs>&   inputs,
                                                    GemmProblemType&           problemtype);

        /*! \ingroup library_module
        *  \brief Sets up the grouped GEMM problem from hipBLASLt structures
        *
        *  \details
        *  This function sets up the grouped GEMM problem from hipBLASLt structures. For more information
        * about the structures, see hipblasLtMatmul.
        *
        *  @param[in]
        *  matmul_descr              Vectors of handle to a previously created matrix
        * multiplication descriptor of type \ref hipblasLtMatmulDesc_t.
        *  @param[in]
        *  alpha,beta              Vectors of type float used in the multiplication.
        *  @param[in]
        *  matA,matB,matC,matD Vectors of handles to the previously created matrix
        * layout descriptors of type \ref hipblasLtMatrixLayout_t.
        *  @param[in]
        *  A,B,C                   Vectors of pointers to the GPU memory associated
        * with the corresponding descriptors \p matA, \p matB, and \p matC.
        *  @param[out]
        *  D                       Vector of pointers to the GPU memory associated with
        * the descriptor \p matD.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_EXECUTION_FAILED  If HIP reported an
        * execution error from the device. \retval HIPBLAS_STATUS_ARCH_MISMATCH     If
        * the configured operation cannot be run using the selected device. \retval
        * HIPBLAS_STATUS_NOT_SUPPORTED     If the current implementation on the
        * selected device doesn't support the configured operation. \retval
        * HIPBLAS_STATUS_INVALID_VALUE     If the parameters are unexpectedly NULL, in
        * conflict, or in an impossible configuration.
        *  \retval HIBLAS_STATUS_NOT_INITIALIZED    If the hipBLASLt handle has not been
        * initialized.
        *  \retval HIPBLAS_STATUS_INTERNAL_ERROR    If a size or leading dimension in any of the
        * layouts, or, for a batch count above 1, a batch stride, is 2^32 elements or more. See
        * \ref hipblasLtMatrixLayoutAttribute_t.
        */
        HIPBLASLT_EXPORT hipblasStatus_t
            setProblem(std::vector<hipblasLtMatmulDesc_t>&   matmul_descr,
                       std::vector<void*>&                   alpha,
                       std::vector<void*>&                   A,
                       std::vector<hipblasLtMatrixLayout_t>& matA,
                       std::vector<void*>&                   B,
                       std::vector<hipblasLtMatrixLayout_t>& matB,
                       std::vector<void*>&                   beta,
                       std::vector<void*>&                   C,
                       std::vector<hipblasLtMatrixLayout_t>& matC,
                       std::vector<void*>&                   D,
                       std::vector<hipblasLtMatrixLayout_t>& matD);

        HIPBLASLT_EXPORT std::vector<GemmProblemType> getProblemTypes();

        /*! \ingroup library_module
        *  \brief A helper function to initialize ``DeviceUserArguments`` using the set problems
        * saved in the GEMM object.
        *
        *  @param[in]
        *  hostDeviceUserArgs The DeviceUserArguments structure allocated in the host. The
        *  correct type must be used for DeviceUserArguments.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed successfully.
        */
        HIPBLASLT_EXPORT hipblasStatus_t
            getDefaultValueForDeviceUserArguments(void* hostDeviceUserArgs);

        using GemmInstance::run;

        /*! \ingroup library_module
        *  \brief Run the kernel using ``DeviceUserArguments``.
        *
        *  @param[in]
        *  deviceUserArgs          Pointer to the DeviceUserArguments buffer allocated
        * in the GPU memory. The pointer must be 16B aligned (that is, the lowest 4 bits of the address must
        * be 0).
        *  @param[in]
        *  stream                  The HIP stream where all the GPU work will be
        * submitted.
        *
        *  \retval HIPBLAS_STATUS_SUCCESS           If the operation completed
        * successfully. \retval HIPBLAS_STATUS_INVALID_VALUE If the gemm_count = 0.
        */
        HIPBLASLT_EXPORT hipblasStatus_t run(void* deviceUserArgs, hipStream_t stream);
    };

    /*******************************************************************************
     * Ext APIs
     ******************************************************************************/

    HIPBLASLT_EXPORT std::string gemmType2String(GemmType type);

    /*! \ingroup library_module
     *  \brief Retrieve the possible algorithms.
     *
     *  \details
     *  This function retrieves the possible algorithms for the matrix multiply
     * operation hipblasLtMatmul() function with the given data and compute type.
     * The output is placed in ``heuristicResults`` in order of increasing
     * estimated compute time. It should use matmulIsAlgoSupported() to check if
     * the algorithm supports the problem before executing hipblasLtMatmul().
     *
     *  @param[in]
     *  handle                  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t.
     *  @param[in]
     *  typeGemm Gemm type, for instance, GEMM or GROUPED_GEMM.
     *  @param[in]
     *  opA, opB Transpose settings for A and B.
     *  @param[in]
     *  typeA,typeB,typeC,typeD The data type of matrices A, B, C, and  D.
     *  @param[in]
     *  typeCompute             The compute type.
     *  @param[out]
     *  heuristicResults The algorithm heuristic vector.
     *
     *  \retval HIPBLAS_STATUS_SUCCESS           If the query was successful.
     * heuristicResults is empty when no solution is found.
     * \retval HIPBLAS_STATUS_NOT_SUPPORTED     If no heuristic function is
     * available for the current configuration. \retval HIPBLAS_STATUS_INVALID_VALUE If
     * the solution library could not be loaded.
     */
    HIPBLASLT_EXPORT
    hipblasStatus_t getAllAlgos(hipblasLtHandle_t                              handle,
                                GemmType                                       typeGemm,
                                hipblasOperation_t                             opA,
                                hipblasOperation_t                             opB,
                                hipDataType                                    typeA,
                                hipDataType                                    typeB,
                                hipDataType                                    typeC,
                                hipDataType                                    typeD,
                                hipblasComputeType_t                           typeCompute,
                                std::vector<hipblasLtMatmulHeuristicResult_t>& heuristicResults);

    /*! \ingroup library_module
     *  \brief Retrieve the algorithm index
     *
     *  @param[in]
     *  algo    The algorithm.
     *
     *  \retval int The index of the algorithm, which can be used to get the heuristic
     * results from \ref getAlgosFromIndex. Note that the index might not be valid
     * if the algorithm struct is not initialized properly.
     */
    HIPBLASLT_EXPORT int getIndexFromAlgo(hipblasLtMatmulAlgo_t& algo);

    /*! \ingroup library_module
     *  \brief Retrieve the solution name
     *
     *  @param[in]
     *  handle  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t .
     *  @param[in]
     *  algo    The algorithm.
     *
     *  \retval std::string The solution name of the algorithm, can be used to
     * get heuristic results from \ref getAlgosFromIndex. Returns "" if the
     * index stored in algo < 0. Note that the string may not be valid if the
     * algo struct is not initialized properly.
     */
    HIPBLASLT_EXPORT std::string getSolutionNameFromAlgo(hipblasLtHandle_t      handle,
                                                         hipblasLtMatmulAlgo_t& algo);

    /*! \ingroup library_module
     *  \brief Retrieve the solution UID.
     *
     *  @param[in]
     *  handle  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t .
     *  @param[in]
     *  algo    The algorithm.
     *
     *  \retval uint64_t The solution UID of a solution in the installed library,
     * which \ref getAlgosFromUid resolves back to the solution,
     * or 0 when there is none. The algos that the heuristic, \ref getAllAlgos,
     * \ref getAlgosFromIndex and \ref getAlgosFromUid return store the UID,
     * and it is returned without a lookup. For an algo that stores none, such as
     * one from an earlier build or one built by writing only the solution
     * index, the UID is looked up from the index, which can load a library
     * file the first time. For a kernel registered with
     * hipblasLtLocalKernelRegister, the UID it has now is always looked up,
     * since it can give up the UID an earlier algo stored (see there).
     * 0 is returned for a non-TensileLite algorithm,
     * for prebuilt metadata with no UID, for an index this library does not have,
     * for a JIT kernel, for a kernel registered with hipblasLtLocalKernelRegister
     * that kept no UID (see there), and when the Tensile host failed to
     * initialise; a caller cannot tell these apart. A registered kernel that kept
     * its payload's UID returns it.
     * Logic YAML without a persisted UID receives a build-specific UID during
     * generation. Only UIDs persisted in logic YAML stay stable across rebuilds.
     * A UID is "0u" followed by base62 digits, for example "0uR2wCMAxx2r".
     */
    HIPBLASLT_EXPORT uint64_t getUidFromAlgo(hipblasLtHandle_t            handle,
                                             const hipblasLtMatmulAlgo_t& algo);

    /*! \ingroup library_module
     *  \brief Retrieve the kernel name
     *
     *  @param[in]
     *  handle  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t .
     *  @param[in]
     *  algo    The algorithm.
     *
     *  \retval std::string The kernel name of the algorithm, can be used to
     * get heuristic results from \ref getAlgosFromIndex. Returns "" if the
     * index stored in algo < 0. Note that the string may not be valid if the
     * algo struct is not initialized properly.
     */
    HIPBLASLT_EXPORT std::string getKernelNameFromAlgo(hipblasLtHandle_t      handle,
                                                       hipblasLtMatmulAlgo_t& algo);

    /*! \ingroup library_module
     *  \brief Retrieve the possible algorithms.
     *
     *  \details
     *  This function retrieves the possible algorithms for the matrix multiply
     * operation hipblasLtMatmul() function with the given index.
     * The output is placed in ``heuristicResult`` in order of increasing
     * estimated compute time. A specific solution index cannot be used across
     * different versions of the library. Use matmulIsAlgoSupported() to
     * check whether the algorithm supports the problem before executing hipblasLtMatmul().
     *
     *  @param[in]
     *  handle                  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t.
     *  @param[in]
     *  algoIndex               The algorithm index vector.
     *  @param[out]
     *  heuristicResults         The algorithm heuristic vector.
     *
     *  \retval HIPBLAS_STATUS_SUCCESS           If the query was successful. Verifies the state of
     * heuristicResults.size() > 0 to determine the status of the
     * results. \retval HIPBLAS_STATUS_NOT_SUPPORTED     If no heuristic function is
     * available for the current configuration. \retval HIPBLAS_STATUS_INVALID_VALUE If
     * query indexes are all out of bounds of the solution map.
     */
    HIPBLASLT_EXPORT
    hipblasStatus_t
        getAlgosFromIndex(hipblasLtHandle_t                              handle,
                          std::vector<int>&                              algoIndex,
                          std::vector<hipblasLtMatmulHeuristicResult_t>& heuristicResults);

    /*! \ingroup library_module
     *  \brief Retrieve the algorithms of the given solution UIDs.
     *
     *  \details
     *  Resolves each SolutionUID, as returned by \ref getUidFromAlgo, to the
     * solution it names in the installed library. Unlike an index, a UID that
     * is persisted in the logic YAML names the same solution in every build, so
     * it can be stored and used across library versions. Use matmulIsAlgoSupported()
     * to check whether the algorithm supports the problem before executing
     * hipblasLtMatmul().
     *
     *  ``heuristicResults`` is cleared first. One result is appended for each UID
     * found, in the order of ``algoUid``; a UID the library does not know has no
     * result, so the results do not line up with ``algoUid`` position by position.
     * A UID listed more than once gets one result each time.
     * Zero is never a stored UID. JIT kernels are never returned. A kernel
     * registered with hipblasLtLocalKernelRegister is returned for the UID it
     * kept, if any (see there), on devices it can run on. A payload UID it did
     * not keep resolves to the solution that has it, if any: a shipped one, or
     * a kernel registered earlier that kept it.
     *
     *  No problem is given, so each result has a ``workspaceSize`` and a
     * ``wavesCount`` of 0, and its algo sets no workspace limit. Use the workspace
     * size that matmulIsAlgoSupported() returns for the problem. The first call
     * reads the architecture's UID map, which has one entry per shipped solution,
     * and each UID found loads the library file that holds its solution if no
     * earlier call has.
     *
     *  @param[in]
     *  handle                  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t.
     *  @param[in]
     *  algoUid                 The solution UIDs.
     *  @param[out]
     *  heuristicResults        The algorithm heuristic vector.
     *
     *  \retval HIPBLAS_STATUS_SUCCESS           If every UID was found.
     *  \retval HIPBLAS_STATUS_INVALID_VALUE     If the UID map is loaded and any UID
     * is not in it. The results for the UIDs that were found are still returned.
     *  \retval HIPBLAS_STATUS_NOT_SUPPORTED     If no UID map is loaded, because the
     * library has none (a library built without lazy loading never has one) or it
     * failed to load. No UID can be found in this process, so an empty ``algoUid``
     * checks whether UID lookup is available.
     *  \retval HIPBLAS_STATUS_ARCH_MISMATCH     If ``handle``'s device has another
     * architecture than the first device the process initialized. A process loads
     * one library, for that first device, and its UID map does not name the
     * solutions of other architectures. No results are returned.
     *  \retval HIPBLAS_STATUS_NOT_INITIALIZED   If ``handle`` is null.
     */
    HIPBLASLT_EXPORT
    hipblasStatus_t
        getAlgosFromUid(hipblasLtHandle_t                              handle,
                        const std::vector<uint64_t>&                   algoUid,
                        std::vector<hipblasLtMatmulHeuristicResult_t>& heuristicResults);

    /*! \ingroup library_module
     *  \brief Check whether the algorithm supports the problem for the hipBLASLt API.
     *
     *  For ``HIPBLAS_COMPUTE_32F_FAST_TF32``, this check can also accept the algorithm
     *  using FP32 fallback. It returns the algorithm's required workspace without
     *  changing the descriptor's compute type.
     *
     *  \details
     *  This function updates the problem saved inside the algorithm if the problem is
     * supported. The required ``workspaceSizeInBytes`` is also returned.
     *
     *  @param[in]
     *  handle                  Pointer to the allocated hipBLASLt handle for the
     * hipBLASLt context. See \ref hipblasLtHandle_t.
     *  @param[in]
     *  matmulDesc              Handle to a previously created matrix multiplication
     * descriptor of type \ref hipblasLtMatmulDesc_t.
     *  @param[in]
     *  alpha,beta              Pointers to the scalars used in the multiplication.
     *  @param[in]
     *  Adesc,Bdesc,Cdesc,Ddesc Handles to the previously created matrix layout
     * descriptors of type \ref hipblasLtMatrixLayout_t.
     *  @param[in]
     *  algo The algorithm heuristic.
     *  @param[out]
     *  workspaceSizeInBytes Returns the required workspace size.
     *
     *  \retval HIPBLAS_STATUS_SUCCESS           If the query was successful. The problem is
     * supported by the algorithm.
     *  \retval HIPBLAS_STATUS_INVALID_VALUE     The problem is not supported.
     *  \retval HIPBLAS_STATUS_NOT_SUPPORTED     A, B, C, or D uses ``HIPBLASLT_ORDER_ROW``.
     */
    HIPBLASLT_EXPORT
    hipblasStatus_t matmulIsAlgoSupported(hipblasLtHandle_t       handle,
                                          hipblasLtMatmulDesc_t   matmulDesc,
                                          const void*             alpha,
                                          hipblasLtMatrixLayout_t Adesc,
                                          hipblasLtMatrixLayout_t Bdesc,
                                          const void*             beta,
                                          hipblasLtMatrixLayout_t Cdesc,
                                          hipblasLtMatrixLayout_t Ddesc,
                                          hipblasLtMatmulAlgo_t&  algo,
                                          size_t&                 workspaceSizeInBytes);

    /*! \ingroup library_module
     *  \brief Copy the settings from A matmul to B matmul.
     *
     *  @param[in]
     *  src Source matmul.
     *  @param[out]
     *  dst Return the copied matmul content.
     *
     *  \retval HIPBLAS_STATUS_SUCCESS           If query was successful. The problem is
     * supported by the algorithm.
     * results. \retval HIPBLAS_STATUS_NOT_INITIALIZED Source or dest matmul not initialized.
     */
    HIPBLASLT_EXPORT
    hipblasStatus_t copyMatmul(hipblasLtMatmulDesc_t src, hipblasLtMatmulDesc_t dst);

    /*! \ingroup library_module
     *  \brief Check whether the problem has a tuned solution in the loaded library.
     *
     *  \retval 1  The best solution for the problem matches a tuned size exactly.
     *  \retval 0  The problem is valid, but no tuned size matches it exactly.
     *  \retval -1 An argument is null, or A, B, C, or D uses ``HIPBLASLT_ORDER_ROW``.
     */
    HIPBLASLT_EXPORT
    int matmulIsTuned(hipblasLtHandle_t       handle,
                      hipblasLtMatmulDesc_t   matmulDesc,
                      hipblasLtMatrixLayout_t Adesc,
                      hipblasLtMatrixLayout_t Bdesc,
                      hipblasLtMatrixLayout_t Cdesc,
                      hipblasLtMatrixLayout_t Ddesc);

    /*! \ingroup library_module
     *  \brief Check if a solution is supported for the given heuristic result.
     *
     *  @param[in]
     *  heuristicResultsArray Array of heuristic results to check.
     *  @param[in]
     *  handle The hipBLASLt context handle.
     *  @param[in]
     *  matmulDesc Handle to a previously created matrix multiplication descriptor.
     *  @param[in]
     *  alpha Pointer to the alpha scalar.
     *  @param[in]
     *  matA Handle to the matrix A layout descriptor.
     *  @param[in]
     *  matB Handle to the matrix B layout descriptor.
     *  @param[in]
     *  beta Pointer to the beta scalar.
     *  @param[in]
     *  matC Handle to the matrix C layout descriptor.
     *  @param[in]
     *  matD Handle to the matrix D layout descriptor.
     *  @param[out]
     *  workspaceSize Pointer to receive the required workspace size in bytes.
     *  @param[in,out]
     *  returnAlgoCount Pointer to the algorithm count, incremented if solution is supported.
     *
     *  \retval HIPBLAS_STATUS_SUCCESS If the operation completed successfully.
     *  \retval HIPBLAS_STATUS_INVALID_VALUE If the algorithm is not supported.
     *  \retval HIPBLAS_STATUS_NOT_SUPPORTED If A, B, C, or D uses ``HIPBLASLT_ORDER_ROW``.
     */
    HIPBLASLT_EXPORT
    hipblasStatus_t isSolutionSupported(hipblasLtMatmulHeuristicResult_t* heuristicResultsArray,
                                         hipblasLtHandle_t                  handle,
                                         hipblasLtMatmulDesc_t              matmulDesc,
                                         const void*                        alpha,
                                         hipblasLtMatrixLayout_t            matA,
                                         hipblasLtMatrixLayout_t            matB,
                                         const void*                        beta,
                                         hipblasLtMatrixLayout_t            matC,
                                         hipblasLtMatrixLayout_t            matD,
                                         size_t*                            workspaceSize,
                                         int*                               returnAlgoCount);                      
} // End of namespace hipblasltext
