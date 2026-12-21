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

#include "ProgramOptions.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include "ClientProblemFactory.hpp"
#include "DeviceContext.hpp"
#include "Rotating.hpp"

#include <TensileLite/Client/hostnumerics/MxScaleStorageLayout.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "RunListener.hpp"
#include "SwizzleStaging.hpp"
#include "SynchronizerValidator.hpp"
#include "TimingInstrumentation.hpp"

namespace TensileLite
{
    namespace Client
    {
        inline bool isMXFP4Tensor(const TensorDescriptor& tensor, size_t mxBlock)
        {
            return tensor.dataType() == rocisa::DataType::Float4 && mxBlock > 0;
        }

        inline bool isMXFP4Problem(const ContractionProblemGemm& problem)
        {
            return isMXFP4Tensor(problem.a(), problem.mxBlockA())
                   || isMXFP4Tensor(problem.b(), problem.mxBlockB());
        }

        inline bool isMXTensor(const TensorDescriptor& tensor, size_t mxBlock)
        {
            if(mxBlock == 0)
                return false;
            auto dt = tensor.dataType();
            return dt == rocisa::DataType::Float4 || dt == rocisa::DataType::Float6
                   || dt == rocisa::DataType::BFloat6 || dt == rocisa::DataType::Float8
                   || dt == rocisa::DataType::BFloat8;
        }

        inline bool isMXProblem(const ContractionProblemGemm& problem)
        {
            return isMXTensor(problem.a(), problem.mxBlockA())
                   || isMXTensor(problem.b(), problem.mxBlockB());
        }

        // Problem-indept. from 0~7, and 16, and 23~26 (fixed values for every problem)
        // And problem-dept. from 8~15 (values depend on problem)
        // RandomNegPosLimited: integer -128~128. fp -1.0~1.0
        // UniformLowPrecision (27): uniform random in [-maxVal, maxVal] where maxVal is
        //   the maximum representable value of the target type. Only supported for
        //   low-precision packed types (FP4, FP6, BF6). Produces significantly fewer
        //   zeros than Random by covering the full representable range uniformly.
        enum class InitMode
        {
            Zero = 0, // 0
            One, // 1
            Two, // 2
            Random, // 3
            NaN, // 4
            Inf, // 5
            BadInput, // 6
            BadOutput, // 7
            SerialIdx, // 8
            SerialDim0, // 9
            SerialDim1, // 10
            Identity, // 11
            TrigSin, // 12
            TrigCos, // 13
            TrigAbsSin, // 14
            TrigAbsCos, // 15
            RandomNarrow, // 16
            NegOne, // 17
            Max, // 18
            DenormMin, // 19
            DenormMax, // 20
            RandomNegPosLimited, // 21
            Free, // 22
            TrigIndSin, // 23
            TrigIndCos, // 24
            TrigIndAbsSin, // 25
            TrigIndAbsCos, // 26
            UniformLowPrecision, // 27
            Maf1_0, // 28
            Maf2_0, // 29
            Maf2_0UnitScale, // 30
            Count
        };

        struct DataInitializationKey
        {
            std::uint64_t seed;
            std::uint64_t semanticStream;
            size_t        batchIndex = 0;
        };

        std::uint64_t stableDataInitializationStream(std::string_view semanticName);

        void   initializeHostBufferWithHostNumerics(rocisa::DataType      dataType,
                                                    InitMode              mode,
                                                    void*                 array,
                                                    size_t                elements,
                                                    DataInitializationKey key);
        void   initializeHostBufferWithHostNumerics(rocisa::DataType      dataType,
                                                    InitMode              mode,
                                                    void*                 array,
                                                    size_t                elements,
                                                    DataInitializationKey key,
                                                    double                freeValue);
        void   initializeHostBufferWithHostNumerics(rocisa::DataType        dataType,
                                                    InitMode                mode,
                                                    void*                   array,
                                                    TensorDescriptor const& descriptor,
                                                    DataInitializationKey   key);
        double hostnumericsDoubleValue(InitMode              mode,
                                       DataInitializationKey key,
                                       double                freeValue = 0.0);
        double hostnumericsUniformDouble(double lower, double upper, DataInitializationKey key);

        static bool IsProblemDependent(InitMode const& mode)
        {
            return mode == InitMode::SerialIdx || mode == InitMode::SerialDim0
                   || mode == InitMode::SerialDim1 || mode == InitMode::Identity
                   || mode == InitMode::TrigSin || mode == InitMode::TrigCos
                   || mode == InitMode::TrigAbsSin || mode == InitMode::TrigAbsCos
                   || mode == InitMode::Maf2_0 || mode == InitMode::Maf2_0UnitScale
                   || mode == InitMode::Maf1_0;
        }

        static bool IsRandomLike(InitMode const& mode)
        {
            return mode == InitMode::Random || mode == InitMode::RandomNarrow
                   || mode == InitMode::RandomNegPosLimited
                   || mode == InitMode::UniformLowPrecision;
        }

        std::string ToString(InitMode mode);

        std::ostream& operator<<(std::ostream& stream, InitMode const& mode);
        std::istream& operator>>(std::istream& stream, InitMode& mode);

        const int pageSize = 2 * 1024 * 1024;

        enum class BoundsCheckMode
        {
            Disable = 0,
            NaN,
            GuardPageFront,
            GuardPageBack,
            GuardPageAll,
            MaxMode
        };

        std::ostream& operator<<(std::ostream& stream, BoundsCheckMode const& mode);
        std::istream& operator>>(std::istream& stream, BoundsCheckMode& mode);

        enum class PruneSparseMode
        {
            PruneRandom = 0, // random
            PruneXX00, // XX00  0x4
            PruneX0X0, // X0X0  0x8
            Prune0XX0, // 0XX0  0x9
            PruneX00X, // X00X  0xc
            Prune0X0X, // 0X0X  0xd
            Prune00XX, // 00XX  0xe
            MaxPruneMode
        };

        std::ostream& operator<<(std::ostream& stream, PruneSparseMode const& mode);
        std::istream& operator>>(std::istream& stream, PruneSparseMode& mode);

        void initCPUSparseInput(PruneSparseMode         mode,
                                void*                   dstPruned,
                                void*                   dstCompressed,
                                void*                   dstMeta,
                                TensorDescriptor const& tensor,
                                TensorDescriptor const& tensorC,
                                TensorDescriptor const& tensorMeta,
                                size_t                  dim,
                                bool                    metadataLayout);

        class DataInitialization : public RunListener
        {
        public:
            static double GetRepresentativeBetaValue(po::variables_map const& args);

            DataInitialization(po::variables_map const&    args,
                               ClientProblemFactory const& problemFactory);
            ~DataInitialization();

            // Version of the host-side inputs (A, B, MX scales, ...) that the CPU reference
            // reads. It is incremented at every point where those buffers are actually rewritten,
            // so it is the single source of truth for "have the reference inputs changed?".
            // Consumers (ReferenceValidator) remember the epoch they computed with and only
            // recompute when it moved; they must not re-derive the answer from their own
            // conditions (arch, solution format, ...), which is how the two checks used to drift.
            using InputEpoch = size_t;


            // Problem-level epoch, for use right after prepareCPUInputs().
            InputEpoch inputEpoch() const
            {
                return m_inputEpoch;
            }

            // Per-solution epoch. Only valid once preSolution() has run for `solution`, because
            // that is where the inputs are refreshed. Throws otherwise so a listener-ordering
            // mistake is a loud error instead of a stale reference.
            InputEpoch inputEpoch(ContractionSolution const* solution) const
            {
                if(solution == nullptr || solution != m_currentSolution)
                    throw std::logic_error(
                        "DataInitialization::inputEpoch(solution) called before "
                        "DataInitialization::preSolution() ran for that solution; "
                        "DataInitialization must be registered before its consumers.");
                return m_inputEpoch;
            }

            /**
             * Returns a ContractionInputs object with pointers to CPU memory,
             * suitable for using to calculate reference results.
             */
            std::shared_ptr<ProblemInputs> prepareCPUInputs(ContractionProblem const* problem)
            {
                if(auto groupedProblem
                   = dynamic_cast<ContractionProblemGroupedGemm const*>(problem))
                {
                    return prepareCPUInputs(*groupedProblem);
                }
                else if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(problem))
                {
                    return prepareCPUInputs(*gemmProblem);
                }
                else
                {
                    throw std::runtime_error(
                        "[DataInitialization] Failed to cast to any ContractionProblem");
                }
            }

            std::shared_ptr<ProblemInputs>
                prepareCPUInputs(ContractionProblemGroupedGemm const& problem)
            {
                if(m_cpuInit && m_curBoundsCheck == BoundsCheckMode::Disable
                   && !m_problemDependentData)
                {
                    std::vector<void**> bPtr;
                    if(m_validateOutput)
                        resetOutput(m_cpuPtrs,
                                    bPtr,
                                    m_maxElements,
                                    m_groupedOffsets,
                                    problem.gemms[0],
                                    hipMemcpyHostToHost);
                }
                else
                {
                    if(m_problemDependentData)
                        initializeCPUInputs(problem);
                    std::vector<void**> bPtr;
                    copyInputs(m_cpuPtrs,
                               bPtr,
                               m_maxElements,
                               m_groupedOffsets,
                               problem.gemms[0],
                               hipMemcpyHostToHost);
                    m_cpuInit = false;
                }
                initializeConstantInputs(problem.gemms[0]);

                return ConvertToProblemInputs(problem.gemms[0], false);
            }

            std::shared_ptr<ProblemInputs> prepareCPUInputs(ContractionProblemGemm const& problem)
            {
                if(m_cpuInit && m_curBoundsCheck == BoundsCheckMode::Disable
                   && !m_problemDependentData)
                {
                    std::vector<void**> bPtr;
                    if(m_validateOutput)
                        resetOutput(m_cpuPtrs,
                                    bPtr,
                                    m_maxElements,
                                    m_groupedOffsets,
                                    problem,
                                    hipMemcpyHostToHost);
                }
                else
                {
                    if(m_problemDependentData)
                        initializeCPUInputs(problem);
                    std::vector<void**> bPtr;
                    copyInputs(m_cpuPtrs,
                               bPtr,
                               m_maxElements,
                               m_groupedOffsets,
                               problem,
                               hipMemcpyHostToHost);
                    m_cpuInit = false;
                }
                initializeConstantInputs(problem);

                return ConvertToProblemInputs(problem, false);
            }

            /**
   * Returns a ProblemInputs object with pointers to GPU memory,
   * suitable for using to run the kernel.
   */
            // A temporarily wrapper
            std::shared_ptr<ProblemInputs> prepareGPUInputs(ContractionProblem const* problem)
            {
                if(auto groupedProblem
                   = dynamic_cast<ContractionProblemGroupedGemm const*>(problem))
                {
                    return prepareGPUInputs(*groupedProblem);
                }
                else if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(problem))
                {
                    return prepareGPUInputs(*gemmProblem);
                }
                else
                    throw std::runtime_error("Failed to cast to any ContractionProblem.");
            }

            std::shared_ptr<ProblemInputs>
                prepareGPUInputs(ContractionProblemGroupedGemm const& problem)
            {
                if(m_numRunsInSolution > 0 && m_curBoundsCheck == BoundsCheckMode::GuardPageFront
                   && m_boundsCheck == BoundsCheckMode::GuardPageAll)
                    m_curBoundsCheck = BoundsCheckMode::GuardPageBack;

                hipMemcpyKind kind;

                if(m_keepPristineCopyOnGPU && !m_problemDependentData)
                {
                    // use gpu pristine
                    kind = hipMemcpyDeviceToDevice;
                }
                else
                {
                    // use cpu pristine
                    kind = hipMemcpyHostToDevice;
                }

                if(m_preparedGPUProblem && m_curBoundsCheck == BoundsCheckMode::Disable
                   && !m_problemDependentData)
                {
                    if(m_validateOutput)
                    {
                        resetOutput(m_gpuPtrs,
                                    m_gpuBatchPtrs,
                                    m_maxElements,
                                    m_groupedOffsets,
                                    problem.gemms[0],
                                    kind);
                    }
                    if(m_preparedGPUProblem == &problem)
                        return m_cachedGPUInputs;
                }
                else
                {
                    // Update CPU Inputs if prepareGPUInputs is not called.
                    if(m_cpuPtrs.empty() && m_problemDependentData)
                        initializeCPUInputs(problem);
                    if(m_problemDependentData)
                        copyValidToGPUBuffer(problem.gemms[0]);

                    // gpu to gpu. When this call sets up the fast path above, later, possibly
                    // larger, problems reuse these buffers without copying: copy them whole.
                    copyInputs(m_gpuPtrs,
                               m_gpuBatchPtrs,
                               m_maxElements,
                               m_groupedOffsets,
                               problem.gemms[0],
                               hipMemcpyDeviceToDevice,
                               m_curBoundsCheck == BoundsCheckMode::Disable
                                   && !m_problemDependentData);
                }
                m_preparedGPUProblem = nullptr;
                initializeGPUBatchedInputs(problem.gemms[0]);

                if(m_cpuPtrs.empty())
                    initializeConstantInputs(problem.gemms[0]);

                m_cachedGPUInputs = ConvertToProblemInputs(problem.gemms[0], true);
                m_preparedGPUProblem = &problem;
                return m_cachedGPUInputs;
            }

            std::shared_ptr<ProblemInputs> prepareGPUInputs(ContractionProblemGemm const& problem)
            {
                if(m_numRunsInSolution > 0 && m_curBoundsCheck == BoundsCheckMode::GuardPageFront
                   && m_boundsCheck == BoundsCheckMode::GuardPageAll)
                    m_curBoundsCheck = BoundsCheckMode::GuardPageBack;

                hipMemcpyKind kind;

                const bool needSwizzle   = problem.swizzleTensorA() || problem.swizzleTensorB();
                const bool needMXSwizzle = problem.mxBlockA() != 0 || problem.mxBlockB() != 0;

                if(needMXSwizzle || (m_keepPristineCopyOnGPU && !m_problemDependentData))
                {
                    // use gpu pristine — MX problems always have a valid GPU
                    // pristine copy after the first slow-path eval, so a
                    // validated cache hit can restore D via D2D instead of H2D.
                    kind = hipMemcpyDeviceToDevice;
                }
                else
                {
                    // use cpu pristine
                    kind = hipMemcpyHostToDevice;
                }

                const bool swizzled = needSwizzle || needMXSwizzle;
                const bool mxInputsReusable
                    = !needMXSwizzle
                      || m_mxScaleLayout
                             == hipblaslt::hostnumerics::MxScaleStorageLayout::FastDimensionTiles;
                const int  currentMxScaleFormat = (m_currentSolution && needMXSwizzle)
                                                      ? m_currentSolution->problemType.mxScaleFormat
                                                      : -1;
                const bool currentSwizzlePadTo64
                    = !m_currentSolution
                      || detail::swizzledKPadsTo64Bytes(
                          rocisa::DataType::Float4, m_currentSolution->sizeMapping.useSubtileImpl);

                // Swizzled buffers are tied to the problem, input data and kernel layout.
                const bool inputsUnchanged
                    = swizzled ? (mxInputsReusable && m_preparedGPUProblem == &problem
                                  && m_gpuSwizzledEpoch == m_inputEpoch
                                  && (!needMXSwizzle || currentMxScaleFormat == m_gpuMxScaleFormat)
                                  && (!needSwizzle || currentSwizzlePadTo64 == m_gpuSwizzlePadTo64))
                               : !m_problemDependentData;

                // Validation resets every active output slot in rotation mode 1.
                const bool hasExtraRotatingSlots = m_rotatingMode == 1 && m_activeRotatingSlots > 1;
                const bool fastPathEligible      = m_curBoundsCheck == BoundsCheckMode::Disable
                                              && inputsUnchanged
                                              && !(m_verifyUploadSkip && swizzled)
                                              && !(hasExtraRotatingSlots && m_validateOutput);

                if(m_preparedGPUProblem && fastPathEligible)
                {
                    // The Synchronizer buffer is written by StreamK / GSU / amax
                    // kernels during execution and must start as all-zeros for the
                    // next launch.  The slow path clears it via copyInputs (which
                    // copies the zero-initialized pristine buffer); the fast path
                    // zeroes it only when the selected kernel might use it.
                    if(solutionMayUseSynchronizer(m_currentSolution))
                    {
                        auto const& syncDesc
                            = problem.tensors()[ContractionProblemGemm::TENSOR::Synchronizer];
                        if(syncDesc.totalAllocatedBytes() > 0
                           && m_gpuPtrs.size() > static_cast<size_t>(
                                  ContractionProblemGemm::TENSOR::Synchronizer)
                           && m_gpuPtrs[ContractionProblemGemm::TENSOR::Synchronizer] != nullptr)
                        {
                            HIP_CHECK_EXC(
                                hipMemset(m_gpuPtrs[ContractionProblemGemm::TENSOR::Synchronizer],
                                          0,
                                          syncDesc.totalAllocatedBytes()));
                        }
                    }

                    if(m_validateOutput)
                    {
                        ScopedTimer timer(gpuInputCategory("gpu_input_reset_fast_reset_output",
                                                           "gpu_input_prep_fast_reset_output"));
                        resetOutput(m_gpuPtrs,
                                    m_gpuBatchPtrs,
                                    m_maxElements,
                                    m_groupedOffsets,
                                    problem,
                                    kind);
                    }
                    if(m_preparedGPUProblem == &problem)
                    {
                        initializeGPUBatchedInputs(problem);
                        return m_cachedGPUInputs;
                    }
                }
                else
                {
                    {
                        ScopedTimer slowPathMarker(gpuInputCategory("gpu_input_reset_slow_path",
                                                                    "gpu_input_prep_slow_path"));
                    }
                    // Buffers are reusable only after preparation completes.
                    m_preparedGPUProblem = nullptr;
                    m_gpuSwizzledEpoch.reset();
                    // Update CPU Inputs if prepareGPUInputs is not called.
                    if(m_cpuPtrs.empty() && m_problemDependentData && !m_cpuInputsReadyForProblem)
                    {
                        ScopedTimer timer(gpuInputCategory("gpu_input_reset_init_cpu_inputs",
                                                           "gpu_input_prep_init_cpu_inputs"));
                        initializeCPUInputs(problem);
                        m_cpuInputsReadyForProblem = m_currentSolution != nullptr;
                    }
                    if(m_problemDependentData)
                    {
                        ScopedTimer timer(gpuInputCategory("gpu_input_reset_copy_valid_to_gpu",
                                                           "gpu_input_prep_copy_valid_to_gpu"));
                        copyValidToGPUBuffer(problem);
                    }
                    if(needSwizzle || needMXSwizzle)
                    {
                        ScopedTimer timer(gpuInputCategory("gpu_input_reset_copy_swizzled",
                                                           "gpu_input_prep_copy_swizzled"));
                        copySwizzledToGPUBuffer(problem);
                    }

                    // gpu to gpu. When this call sets up the fast path above, later, possibly
                    // larger, problems reuse these buffers without copying: copy them whole.
                    {
                        ScopedTimer timer(gpuInputCategory("gpu_input_reset_copy_inputs_d2d",
                                                           "gpu_input_prep_copy_inputs_d2d"));
                        copyInputs(m_gpuPtrs,
                                   m_gpuBatchPtrs,
                                   m_maxElements,
                                   m_groupedOffsets,
                                   problem,
                                   hipMemcpyDeviceToDevice,
                                   fastPathEligible);
                    }
                    if(m_rotatingMode == 1 && m_rotatingBuffer > 0)
                    {
                        ScopedTimer timer(gpuInputCategory("gpu_input_reset_rotating_init",
                                                           "gpu_input_prep_rotating_init"));
                        auto const& mem = m_rm->getRotatingMemory();
                        // init mode 1 rotating data
                        for(size_t j = 1; j < mem.size(); j++)
                            for(size_t i = 0; i < m_vdata.size(); i++)
                            {
                                auto& desc = problem.tensors()[i];
                                auto  it   = m_vdata[i].pristine.find(desc.dataType());
                                if(it != m_vdata[i].pristine.end())
                                {
                                    auto& p = it->second;
                                    if(i <= ContractionProblemGemm::TENSOR::METADATA)
                                        HIP_CHECK_EXC(hipMemcpy(mem[j][i].data.get(),
                                                                p.gpuInput.current.get(),
                                                                mem[j][i].size,
                                                                hipMemcpyDeviceToDevice));
                                }
                            }
                    }
                }
                m_preparedGPUProblem = nullptr;
                {
                    ScopedTimer timer(gpuInputCategory("gpu_input_reset_batched_inputs",
                                                       "gpu_input_prep_batched_inputs"));
                    initializeGPUBatchedInputs(problem);
                }

                if(m_cpuPtrs.empty())
                {
                    ScopedTimer timer(gpuInputCategory("gpu_input_reset_constant_inputs",
                                                       "gpu_input_prep_constant_inputs"));
                    initializeConstantInputs(problem);
                }

                {
                    ScopedTimer timer(gpuInputCategory("gpu_input_reset_convert_to_inputs",
                                                       "gpu_input_prep_convert_to_inputs"));
                    m_cachedGPUInputs = ConvertToProblemInputs(problem, true);
                }
                m_preparedGPUProblem = &problem;
                if(swizzled)
                    m_gpuSwizzledEpoch = m_inputEpoch;
                m_gpuMxScaleFormat  = currentMxScaleFormat;
                m_gpuSwizzlePadTo64 = currentSwizzlePadTo64;
                return m_cachedGPUInputs;
            }

            std::vector<std::shared_ptr<ProblemInputs>>
                prepareRotatingGPUOutput(int32_t                        maxRotatingBufferNum,
                                         ContractionProblem const*      problem,
                                         std::shared_ptr<ProblemInputs> inputs,
                                         hipStream_t                    stream);

            template <typename S>
            void initArray(rocisa::DataType      dataType,
                           InitMode              initMode,
                           void*                 array,
                           S                     descriptor,
                           DataInitializationKey key)
            {
                initializeHostBufferWithHostNumerics(dataType, initMode, array, descriptor, key);
            }

            size_t workspaceSize() const
            {
                return m_workspaceSize;
            }

            BoundsCheckMode getCurBoundsCheck()
            {
                return m_curBoundsCheck;
            }

            virtual bool needMoreBenchmarkRuns() const override
            {
                return false;
            }
            virtual void preBenchmarkRun() override {}
            virtual void postBenchmarkRun() override {}
            // --split-devices: this instance serves one device, which runs its slice of the
            // problem the listeners are given.
            void setSlice(ClientProblemFactory const* fullFactory, size_t device)
            {
                m_sliceFactory = fullFactory;
                m_sliceDevice  = device;
            }

            virtual void preProblem(ContractionProblem* const problem) override
            {
                m_cpuPtrs.clear();
                ContractionProblem* current = problem;
                if(m_sliceFactory)
                    current = m_sliceFactory->sliceProblem(problem, m_sliceDevice);
                m_currentGemmProblem       = dynamic_cast<ContractionProblemGemm const*>(current);
                m_currentSolution          = nullptr;
                m_mxPreswizzleMiK          = -1;
                m_cpuInputsReadyForProblem = false;
                m_gpuSwizzledEpoch.reset();
                m_activeRotatingSlots = 0;
                m_swizzleCache.clear();
            }
            virtual void postProblem() override {}
            virtual void preSolution(ContractionSolution* const solution) override
            {
                m_currentSolution = solution;
                // Re-init MX inputs for solution-dependent HostPreSwizzle. The
                // swizzled scale layout only depends on the solution's MFMA K,
                // so consecutive solutions sharing it reuse the uploaded data.
                bool needsMXReinit = false;
                {
                    ScopedTimer timer("pre_solution_mx_check");
                    needsMXReinit
                        = m_currentSolution != nullptr && m_currentGemmProblem != nullptr
                          && !m_gpuPtrs.empty()
                          && needsSolutionDependentMXPreswizzle(*m_currentGemmProblem,
                                                                m_currentSolution)
                          && static_cast<int>(m_currentSolution->sizeMapping.matrixInstruction[2])
                                 != m_mxPreswizzleMiK;
                }
                if(needsMXReinit)
                {
                    ScopedDevice device(m_deviceId);
                    m_mxPreswizzleMiK
                        = static_cast<int>(m_currentSolution->sizeMapping.matrixInstruction[2]);
                    // The steps below run for every solution that passes the gate above. Report
                    // them separately depending on whether initializeMXData rewrote the canonical
                    // host inputs; GPU-only swizzle rebuilding does not advance the epoch.
                    InputEpoch const epochBefore = m_inputEpoch;
                    {
                        ScopedTimer timer("pre_solution_mx_init_data");
                        initializeMXData(*m_currentGemmProblem);
                    }
                    bool const regenerated = m_inputEpoch != epochBefore;
                    {
                        ScopedTimer timer(regenerated
                                              ? "pre_solution_mx_copy_valid_to_gpu_after_regen"
                                              : "pre_solution_mx_copy_valid_to_gpu_no_regen");
                        copyValidToGPUBuffer(*m_currentGemmProblem);
                    }
                    {
                        ScopedTimer timer(regenerated
                                              ? "pre_solution_mx_copy_inputs_d2d_after_regen"
                                              : "pre_solution_mx_copy_inputs_d2d_no_regen");
                        copyInputs(m_gpuPtrs,
                                   m_gpuBatchPtrs,
                                   m_maxElements,
                                   m_groupedOffsets,
                                   *m_currentGemmProblem,
                                   hipMemcpyDeviceToDevice);
                    }
                    if(!regenerated || m_cpuPtrs.empty())
                        return;

                    // The reference holds the prepared pointers, which may start after a guard.
                    ScopedTimer cpuSyncTimer("pre_solution_mx_cpu_sync_after_regen");
                    for(int ti : {ContractionProblemGemm::TENSOR::A,
                                  ContractionProblemGemm::TENSOR::B,
                                  ContractionProblemGemm::TENSOR::MXSA,
                                  ContractionProblemGemm::TENSOR::MXSB})
                    {
                        if(m_cpuPtrs[ti] == nullptr)
                            continue;
                        auto const& desc  = m_currentGemmProblem->tensors()[ti];
                        auto const& valid = m_vdata[ti].pristine.at(desc.dataType()).cpuInput.valid;
                        if(m_curBoundsCheck == BoundsCheckMode::NaN)
                            hip::CopyTensorVoid(
                                m_cpuPtrs[ti], valid.get(), desc, hipMemcpyHostToHost);
                        else
                            std::memcpy(m_cpuPtrs[ti], valid.get(), desc.totalAllocatedBytes());
                    }
                }
            }
            virtual void postSolution() override
            {
                if(m_boundsCheck == BoundsCheckMode::GuardPageAll)
                {
                    m_numRunsInSolution = 0;
                    m_curBoundsCheck    = BoundsCheckMode::GuardPageFront;
                }
            }
            virtual bool needMoreRunsInSolution() const override
            {
                return m_numRunsInSolution < m_numRunsPerSolution;
            };

            virtual size_t numWarmupRuns() override
            {
                if(m_numRunsInSolution < m_numRunsPerSolution)
                    return 1;
                return 0;
            };
            virtual void setNumWarmupRuns(size_t count) override {}
            virtual void preWarmup() override {}
            virtual void postWarmup(TimingEvents const& startEvents,
                                    TimingEvents const& stopEvents) override
            {
            }
            virtual void validateWarmups(std::vector<size_t> const& slots,
                                         TimingEvents const&        startEvents,
                                         TimingEvents const&        stopEvents) override
            {
                m_numRunsInSolution++;
            }

            virtual size_t numSyncs() override
            {
                return 0;
            }
            virtual void setNumSyncs(size_t count) override {}
            virtual void preSyncs() override {}
            virtual void postSyncs() override {}

            virtual size_t numEnqueuesPerSync() override
            {
                return 0;
            }
            virtual void setNumEnqueuesPerSync(size_t count) override {}
            virtual void preEnqueues() override {}
            virtual void postEnqueues(TimingEvents const& startEvents,
                                      TimingEvents const& stopEvents) override
            {
            }
            virtual void validateEnqueues(std::vector<size_t> const& slots,
                                          TimingEvents const&        startEvents,
                                          TimingEvents const&        stopEvents) override
            {
            }

            virtual void finalizeReport() override
            {
                if(m_verifyUploadSkip)
                {
                    std::cout << "Verified " << m_verifiedUploadSkips
                              << " skipped GPU input uploads against the host data." << std::endl;
                    std::cout << "Verified " << m_verifiedBatchedPointerSkips
                              << " skipped GPU batched-pointer uploads." << std::endl;
                }
            }

            virtual int error() const override
            {
                return 0;
            }

        protected:
            // Memory input for class DataInitialization
            struct MemoryInput
            {
                std::shared_ptr<void>  current;
                std::shared_ptr<void>  valid;
                std::shared_ptr<void>  bad;
                std::shared_ptr<void*> batch;
            };

            // Everything a batched-pointer array (gpuInput.batch) is built from: the start
            // pointer of batch 0 (the current buffer plus the bounds-check padding) and the
            // tensor's batch sizes and byte strides.
            struct BatchedPointersKey
            {
                uint8_t*            base = nullptr;
                std::vector<size_t> batchSizes;
                std::vector<size_t> batchByteStrides;

                bool operator==(BatchedPointersKey const&) const = default;
            };

            // Pristine unit for each allocated memory
            struct PristineUnit
            {
                size_t                        maxElements;
                std::vector<size_t>           groupedGemmOffsets;
                std::vector<TensorDescriptor> initDescriptor;
                MemoryInput                   cpuInput;
                MemoryInput                   gpuInput;

                // What gpuInput.valid holds: the first gpuValidElements elements of
                // cpuInput.valid as of input epoch gpuValidEpoch. 0 elements means unknown (not
                // written yet, or last written with another layout, e.g. a swizzled copy).
                InputEpoch gpuValidEpoch    = 0;
                size_t     gpuValidElements = 0;
                struct SwizzledLayout
                {
                    TensorDescriptor descriptor;
                    bool             padTo64Bytes;
                };
                std::optional<SwizzledLayout> gpuSwizzle;

                // What gpuInput.batch holds: the pointers built from this key. Empty means
                // unknown (not written yet).
                std::optional<BatchedPointersKey> gpuBatchKey;

                MemoryInput& getInputByKind(hipMemcpyKind kind)
                {
                    if(kind == hipMemcpyHostToHost || kind == hipMemcpyDeviceToHost)
                        return cpuInput;
                    return gpuInput;
                }
            };

            // Properties for each tensor (arranged in index)
            struct VectorDataInitProperties
            {
                std::string                              name;
                InitMode                                 init;
                std::map<rocisa::DataType, PristineUnit> pristine;
            };

            // Properties for each constants (arranged in index)
            struct ConstDataInitProperties
            {
                std::string      name;
                InitMode         init;
                rocisa::DataType dataType;
                double           freeValue; // For InitMode::Free
                ConstantVariant  value;
            };

            void allocNewCPUInputs();

            void allocNewGPUInputs();

            void copyValidToGPUBuffer(ContractionProblemGemm const& problem);

            void copySwizzledToGPUBuffer(ContractionProblemGemm const& problem);

            // Uploads the first `elements` elements of p.cpuInput.valid to p.gpuInput.valid
            // unless gpuInput.valid already holds them for the current input epoch (then, with
            // m_verifyUploadSkip, reads them back and throws if they differ). Returns
            // gpuInput.valid.
            void* uploadValidToGPU(TensorDescriptor const& desc, PristineUnit& p, size_t elements);

            // Every writer of gpuInput.valid other than uploadValidToGPU calls this (or sets the
            // tag to what it wrote).
            static void invalidateGPUValid(PristineUnit& p)
            {
                p.gpuValidElements = 0;
                p.gpuSwizzle.reset();
            }

            void initializeGPUBatchedInputs(ContractionProblemGemm const& problem);

            // The start pointer of each batch of the tensor described by key.
            static std::vector<uint8_t*> batchedPointers(BatchedPointersKey const& key);

            // Uploads to p.gpuInput.batch the start pointer of each batch of `tensor`, whose
            // batch 0 starts at `base`, unless p.gpuBatchKey says it already holds them (then,
            // with m_verifyUploadSkip, reads them back and throws if they differ).
            // An unaddressable sub-byte batch has no pointer array in strided mode.
            void** uploadBatchedPointers(PristineUnit&              p,
                                         uint8_t*                   base,
                                         TensorDescriptor const&    tensor,
                                         std::vector<size_t> const& batchIdx,
                                         bool                       required);

            void initializeCPUInputs(ContractionProblemGroupedGemm const& problem);
            void initializeCPUInputs(ContractionProblemGemm const& problem);

            void initializeConstantInputs(ContractionProblemGemm const& problem);

            void initializeMXData(ContractionProblemGemm const& problem);

            void initNonMXSideWithMXGenerator(int                     dataTensorEnum,
                                              int                     scaleTensorEnum,
                                              TensorDescriptor const& dataDesc,
                                              bool                    transposed,
                                              bool                    isMatrixA);

            // True when swizzled MX scales depend on the solution.
            bool needsSolutionDependentMXPreswizzle(ContractionProblemGemm const& problem,
                                                    ContractionSolution const*    solution) const
            {
                return isMXProblem(problem) && m_mxScaleFormat > 0
                       && m_mxScaleLayout == hipblaslt::hostnumerics::MxScaleStorageLayout::Tile32x8
                       && solution != nullptr && solution->problemType.mxScaleFormat == 1;
            }

            // Number of elements of pristine unit p (tensor i) that hold the current problem's
            // data, i.e. what a copy of its buffers must cover.
            size_t problemExtentElements(ContractionProblemGemm const& problem,
                                         size_t                        i,
                                         PristineUnit const&           p) const;

            // Copies each tensor's valid data to its current buffer. Disable mode (and the
            // GuardPageFront run, which shares its layout) copies the current problem's extent,
            // or the whole buffers with copyWholeBuffers.
            void copyInputs(std::vector<void*>&               ptrs,
                            std::vector<void**>&              batchPtrs,
                            std::vector<size_t>&              maxElements,
                            std::vector<std::vector<size_t>>& offsets,
                            ContractionProblemGemm const&     problem,
                            hipMemcpyKind                     kind,
                            bool                              copyWholeBuffers = false);

            void resetOutput(std::vector<void*>&               ptrs,
                             std::vector<void**>&              batchPtrs,
                             std::vector<size_t>&              maxElements,
                             std::vector<std::vector<size_t>>& offsets,
                             ContractionProblemGemm const&     problem,
                             hipMemcpyKind                     kind);

            template <typename T>
            void setContractionInputs(std::vector<T*>&                      ptrs,
                                      std::vector<void**>&                  batchPtrs,
                                      void*                                 ws,
                                      std::vector<ConstDataInitProperties>& cdata,
                                      std::vector<size_t>                   maxElements,
                                      bool                                  isGPU,
                                      ContractionInputs*                    inputs);

            void setContractionGroupedInputs(std::vector<void*>&                     ptrs,
                                             std::vector<void**>&                    batchPtrs,
                                             void*                                   ws,
                                             std::vector<ConstDataInitProperties>&   cdata,
                                             bool                                    isGPU,
                                             ContractionProblemGemm const&           problem,
                                             std::vector<std::vector<size_t>> const& offsets,
                                             ContractionGroupedInputs*               inputs);

            std::shared_ptr<ProblemInputs>
                ConvertToProblemInputs(ContractionProblemGemm const& problem, bool isGPU);

            std::vector<VectorDataInitProperties> m_vdata;
            std::vector<std::shared_ptr<void>>    m_guardPages;
            std::vector<void*>                    m_cpuPtrs;
            std::vector<void*>                    m_gpuPtrs;
            std::vector<std::vector<size_t>>      m_groupedOffsets;
            std::vector<size_t>                   m_maxElements;
            std::vector<void**>                   m_gpuBatchPtrs;
            std::shared_ptr<void>                 m_workspacePristine;
            std::vector<ConstDataInitProperties>  m_cdata;

            bool m_cpuInit = false;
            // Independent data can span problems; each problem still needs its own batch geometry.
            ContractionProblem const* m_preparedGPUProblem = nullptr;

            std::shared_ptr<ProblemInputs> m_cachedGPUInputs;

            size_t        m_maxBatch;
            std::uint64_t m_initializationSeed;

            size_t m_workspaceSize;

            bool m_stridedBatched;

            int    m_sparse;
            size_t m_aMaxLogicalElements; //for sparse

            bool m_cEqualsD;

            ActivationType m_activationType;

            bool m_validateOutput = false;

            /// If true, we will allocate an extra copy of the inputs on the GPU.
            /// This will improve performance as we don't have to copy from the CPU
            /// with each kernel launch, but it will use extra memory.
            bool m_keepPristineCopyOnGPU = true;

            /// If set "::NaN", we will initialize all out-of-bounds inputs to NaN, and
            /// all out-of-bounds outputs to a known value. This allows us to
            /// verify that out-of-bounds values are not used or written to.
            /// If set "::GuardPageFront/::GuardPageBack", we will allocate matrix memory
            /// with page aligned, and put matrix start/end address to memory start/end address.
            /// Out-of-bounds access would trigger memory segmentation faults.
            /// m_boundsCheck keep the setting from args.
            /// m_curBoundsCheck keep the current running boundsCheck mode.
            /// If set "::GuardPageAll", DataInit would need 2 runs per solution.
            /// First run would apply "::GuardPageFront" and second run would apply "::GuardPageBack".
            BoundsCheckMode m_boundsCheck        = BoundsCheckMode::Disable;
            BoundsCheckMode m_curBoundsCheck     = BoundsCheckMode::Disable;
            int             m_numRunsPerSolution = 0;
            int             m_numRunsInSolution  = 0;

            PruneSparseMode m_pruneMode = PruneSparseMode::PruneRandom;
            /// If true, the data is dependent on the problem size (e.g. serial)
            /// and must be reinitialized for each problem. Pristine copy on GPU
            /// cannot be used with problem dependent data.
            bool m_problemDependentData = false;

            int64_t                         m_rotatingBuffer = 0;
            std::shared_ptr<RotatingMemory> m_rm;
            int32_t                         m_rotatingMode = 0;

            int m_deviceId = 0;

            ClientProblemFactory const* m_sliceFactory = nullptr;
            size_t                      m_sliceDevice  = 0;

            ContractionSolution const*    m_currentSolution          = nullptr;
            ContractionProblemGemm const* m_currentGemmProblem = nullptr;
            int                           m_mxPreswizzleMiK          = -1;
            bool                          m_cpuInputsReadyForProblem = false;
            // Swizzled GPU buffers can be reused within the problem while the
            // input epoch, scale format and FP4 K padding match.
            std::optional<InputEpoch> m_gpuSwizzledEpoch;
            int                       m_gpuMxScaleFormat  = -1;
            bool                      m_gpuSwizzlePadTo64 = true;

            // Rotation mode 1 can leave additional output slots to reset.
            size_t m_activeRotatingSlots = 0;

            // Keep host staging bytes when a solution revisits a layout whose
            // device buffer now contains a different layout.
            using SwizzleCacheKey = std::tuple<size_t,
                                               InputEpoch,
                                               rocisa::DataType,
                                               size_t,
                                               size_t,
                                               size_t,
                                               size_t,
                                               size_t,
                                               size_t>;
            std::map<SwizzleCacheKey, std::vector<std::byte>> m_swizzleCache;

            int                                           m_mxDataGenerator = -1;
            int                                           m_mxScaleFormat   = 0;
            hipblaslt::hostnumerics::MxScaleStorageLayout m_mxScaleLayout
                = hipblaslt::hostnumerics::MxScaleStorageLayout::Natural;
            // Set by initializeMXData when a preswizzled scale was uploaded
            // straight into gpuInput.valid (i.e. copySwizzledToGPUBuffer can
            // hand back gpuInput.valid as-is rather than re-swizzling).
            bool m_mxPreswizzledA = false;
            bool m_mxPreswizzledB = false;

            // Scale descriptor most recently swizzled into gpuInput.valid, per
            // tensor index.
            std::map<size_t, TensorDescriptor> m_mxSwizzledDescriptor;
            InputEpoch                         m_inputEpoch = 0;

            // Debug mode (--verify-upload-skip / TENSILELITE_VERIFY_UPLOAD_SKIP=1): every upload
            // skipped by uploadValidToGPU is checked against the host data, every one skipped by
            // uploadBatchedPointers against the pointers it would upload.
            bool   m_verifyUploadSkip            = false;
            size_t m_verifiedUploadSkips         = 0;
            size_t m_verifiedBatchedPointerSkips = 0;
        };

    } // namespace Client
} // namespace TensileLite
