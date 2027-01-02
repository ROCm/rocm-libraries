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

#if HIPBLASLT_ENABLE_MXDATAGENERATOR
#include <mxDataGen.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <map>
#include <omp.h>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>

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
            return dt == rocisa::DataType::Float4
                || dt == rocisa::DataType::Float6
                || dt == rocisa::DataType::BFloat6
                || dt == rocisa::DataType::Float8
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
        // Maf1_0 (28): MAF1.0 (MAF 2025) data init, no RNG. A = sin(idx), every other tensor
        //   cos(idx), with idx = i + j*rows + b*rows*cols over the tensor's logical (unpadded)
        //   layout, rounded once from double to nearest even. ScaleA/ScaleB are filled with
        //   0.5. Block-scaled (MX) sides use mxDataGenerator Maf1_0: every block scale is 0.5
        //   and the data codes are the rounded sin/cos (not divided by the scale).
        // Maf2_0 (29): MAF2.0 data init. N(0,1) for the non-scaled types (Double, Float,
        //   Half, BFloat16, FP8); block-scaled (MX) sides use mxDataGenerator Maf2_0 (E8M0:
        //   2^Binomial scales, FP4 with E4M3/E5M3 scales: N(0.34375, 0.08) scales; data uniform
        //   over the encodings). Deterministic with mxDataGenerator-style seeding;
        //   problem-dependent so each problem's data does not depend on the other problems in
        //   the run.
        // Maf2_0UnitScale (30): the MAF2.0 X=1 rows: MX FP8 and FP4 sides get every block scale
        //   1.0 and N(0,1) data; every other tensor is filled as Maf2_0.
        // Maf2_1 (31): MAF2.1 data init. U[-1, 1] for the non-scaled types (Double, Float, Half,
        //   BFloat16, FP8); block-scaled (MX) sides use mxDataGenerator Maf2_1 (data U[-1, 1]
        //   rounded to the element; E8M0 scales 2^e with e uniform over [-127, 0], E4M3/E5M3
        //   scales U[0, 1] rounded). Seeded like Maf2_0, from its own base.
        // Grouped GEMM does not run mxDataGenerator, so it refuses Maf1_0, Maf2_0,
        //   Maf2_0UnitScale and Maf2_1 on a block-scaled (MX) side (its data or its block scales).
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
            Maf2_1, // 31
            Count
        };

        static int getThreadLocalRandInt()
        {
            thread_local std::mt19937          generator(std::random_device{}());
            std::uniform_int_distribution<int> distribution;
            return distribution(generator);
        }

        static bool IsProblemDependent(InitMode const& mode)
        {
            return mode == InitMode::SerialIdx || mode == InitMode::SerialDim0
                   || mode == InitMode::SerialDim1 || mode == InitMode::Identity
                   || mode == InitMode::TrigSin || mode == InitMode::TrigCos
                   || mode == InitMode::TrigAbsSin || mode == InitMode::TrigAbsCos
                   || mode == InitMode::Maf1_0 || mode == InitMode::Maf2_0
                   || mode == InitMode::Maf2_0UnitScale || mode == InitMode::Maf2_1;
        }

        // The MAF modes prescribe the data of every type, non-block-scaled FP8 included (trig,
        // N(0, 1) or U[-1, 1]), so those operands always take initArray.
        static bool IsMaf(InitMode const& mode)
        {
            return mode == InitMode::Maf1_0 || mode == InitMode::Maf2_0
                   || mode == InitMode::Maf2_0UnitScale || mode == InitMode::Maf2_1;
        }

        // Whether `elements` values of `dataType` fill whole bytes. Sub-byte types are packed back
        // to back (Float4: 4 bits, Float6/BFloat6: 6 bits), so n values take n * bits / 8 bytes.
        // DataTypeInfo's packing is the container size (32 for Float6), not a byte constraint.
        static bool FillsWholeBytes(rocisa::DataType dataType, size_t elements)
        {
            auto const bits
                = static_cast<size_t>(DataTypeInfo::Get(dataType).elementSize * 8.0f + 0.5f);
            return elements * bits % 8 == 0;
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
                    if(m_elementsToValidate)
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
                    if(m_elementsToValidate)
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

                if(m_gpuInit && m_curBoundsCheck == BoundsCheckMode::Disable
                   && !m_problemDependentData)
                {
                    if(m_elementsToValidate)
                    {
                        resetOutput(m_gpuPtrs,
                                    m_gpuBatchPtrs,
                                    m_maxElements,
                                    m_groupedOffsets,
                                    problem.gemms[0],
                                    kind);
                    }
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
                    m_gpuInit = true;
                }
                initializeGPUBatchedInputs(problem.gemms[0]);

                if(m_cpuPtrs.empty())
                    initializeConstantInputs(problem.gemms[0]);

                m_cachedGPUInputs = ConvertToProblemInputs(problem.gemms[0], true);
                return m_cachedGPUInputs;
            }

            std::shared_ptr<ProblemInputs> prepareGPUInputs(ContractionProblemGemm const& problem)
            {
                if(m_numRunsInSolution > 0 && m_curBoundsCheck == BoundsCheckMode::GuardPageFront
                   && m_boundsCheck == BoundsCheckMode::GuardPageAll)
                    m_curBoundsCheck = BoundsCheckMode::GuardPageBack;

                hipMemcpyKind kind;

                bool needSwizzle = problem.swizzleTensorA() || problem.swizzleTensorB();
                bool needMXSwizzle = (problem.mxBlockA() != 0) || (problem.mxBlockB() != 0);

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

                // Determine whether the cached GPU buffers are still valid for
                // this (problem, solution) pair, so the slow path can be skipped.
                //
                // Two mutually exclusive cases:
                //  - swizzled (tensor-swizzle or MX scales): reusable within the
                //    same problem after the first slow-path pass, provided the MX
                //    scale layout is not solution-dependent (gfx950 excluded),
                //    the solution's mxScaleFormat has not changed, and the tensor-
                //    swizzle K-padding has not changed (useSubtileImpl controls
                //    whether Float4 K pads to 32 B or 64 B; see
                //    swizzledKPadsTo64Bytes).
                //  - non-swizzled: reusable whenever the data is problem-independent.
                //
                // m_gpuSwizzledReadyForProblem (reset in preProblem()) ensures the
                // first eval of each new problem always takes the slow path, since
                // m_gpuInit is a client-lifetime flag that never resets per problem.
                bool const swizzled = needSwizzle || needMXSwizzle;
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
                bool mxInputsReusable = !needMXSwizzle
                    || m_mxScaleLayout == MXScaleLayout::GFX1250;
#else
                bool mxInputsReusable = !needMXSwizzle;
#endif
                int currentMxScaleFormat
                    = (m_currentSolution && needMXSwizzle)
                          ? m_currentSolution->problemType.mxScaleFormat : -1;
                bool formatUnchanged
                    = !needMXSwizzle || (currentMxScaleFormat == m_gpuMxScaleFormat);
                bool currentSwizzlePadTo64
                    = !m_currentSolution
                      || detail::swizzledKPadsTo64Bytes(
                             rocisa::DataType::Float4,
                             m_currentSolution->sizeMapping.useSubtileImpl);
                bool swizzlePadUnchanged
                    = !needSwizzle || (currentSwizzlePadTo64 == m_gpuSwizzlePadTo64);

                bool inputsUnchanged = swizzled
                    ? (mxInputsReusable && m_gpuSwizzledReadyForProblem
                       && formatUnchanged && swizzlePadUnchanged)
                    // Note: the non-swizzled branch does not consult the
                    // per-problem latch. If a swizzled problem preceded a
                    // plain one in the same session, m_gpuInit would still be
                    // true and the plain problem could reuse the swizzled
                    // buffers. This cannot happen in practice: swizzleTensorA/B
                    // and mxBlock are ProblemType-level settings, global for
                    // the entire client invocation (set once in
                    // ClientProblemFactory from the YAML/CLI config), so every
                    // problem in a session is either swizzled or not.
                    : !m_problemDependentData;

                // With output validation enabled, use the slow path for rotation
                // mode 1 when extra output slots exist, so D is reset in those
                // slots as well as slot 0. m_activeRotatingSlots is set by
                // prepareRotatingGPUOutput() after the first eval; until then
                // it defaults to 0 (conservative: no extra slots assumed).
                // A launch capped to 1 slot does not need the slow path.
                // Timing-only runs don't need this reset and can still reuse
                // unchanged inputs.
                bool const hasExtraRotatingSlots = m_rotatingMode == 1
                                                   && m_activeRotatingSlots > 1;
                bool const fastPathEligible = m_curBoundsCheck == BoundsCheckMode::Disable
                                              && inputsUnchanged
                                              && !(m_verifyUploadSkip && swizzled)
                                              && !(hasExtraRotatingSlots
                                                   && m_elementsToValidate != 0);

                if(m_gpuInit && fastPathEligible)
                {
                    // The cached inputs point at the batched-pointer arrays, which still hold
                    // the previous problem's batches; skipped when they are unchanged.
                    initializeGPUBatchedInputs(problem);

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
                           && m_gpuPtrs.size()
                                  > static_cast<size_t>(
                                      ContractionProblemGemm::TENSOR::Synchronizer)
                           && m_gpuPtrs[ContractionProblemGemm::TENSOR::Synchronizer] != nullptr)
                        {
                            HIP_CHECK_EXC(hipMemset(
                                m_gpuPtrs[ContractionProblemGemm::TENSOR::Synchronizer],
                                0,
                                syncDesc.totalAllocatedBytes()));
                        }
                    }

                    if(m_elementsToValidate)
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
                    return m_cachedGPUInputs;
                }
                else
                {
                    // This slow path is taken on every call when bounds checking is enabled
                    // (m_curBoundsCheck != Disable), or for problem-dependent data / swizzles.
                    {
                        ScopedTimer slowPathMarker(gpuInputCategory("gpu_input_reset_slow_path",
                                                                    "gpu_input_prep_slow_path"));
                    }
                    // Invalidate the cache before modifying buffers so a mid-restage
                    // exception leaves the state as "not ready" rather than pointing
                    // at half-updated data.
                    m_gpuSwizzledReadyForProblem = false;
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

                // Publish the cache state only after all buffers, batched pointers,
                // and m_cachedGPUInputs are fully prepared. This ensures a mid-
                // restage exception (e.g. HIP_CHECK_EXC) leaves the cache as
                // "not ready" so the next call retries the slow path.
                m_gpuInit                    = true;
                m_gpuSwizzledReadyForProblem = true;
                m_gpuMxScaleFormat           = currentMxScaleFormat;
                m_gpuSwizzlePadTo64          = currentSwizzlePadTo64;

                return m_cachedGPUInputs;
            }

            std::vector<std::shared_ptr<ProblemInputs>>
                prepareRotatingGPUOutput(int32_t                        maxRotatingBufferNum,
                                         ContractionProblem const*      problem,
                                         std::shared_ptr<ProblemInputs> inputs,
                                         hipStream_t                    stream);

            // tensorIndex (ContractionProblemGemm::TENSOR) picks the Maf1_0 function and seeds
            // Maf2_0 and Maf2_1 (initProblemTensor passes tensorIndex + 3 * batch for pointer-array
            // batches).
            template <typename S>
            void initArray(rocisa::DataType dataType,
                           InitMode         initMode,
                           void*            array,
                           S                descriptor,
                           size_t           tensorIndex = 0)
            {
                switch(dataType)
                {
                case rocisa::DataType::Float:
                    initArray<float>(initMode, static_cast<float*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Double:
                    initArray<double>(initMode, static_cast<double*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Half:
                    initArray<Half>(initMode, static_cast<Half*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Int32:
                    initArray<int32_t>(initMode, static_cast<int32_t*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::BFloat16:
                    initArray<BFloat16>(initMode, static_cast<BFloat16*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Int8:
                    initArray<int8_t>(initMode, static_cast<int8_t*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Float8:
                    initArray<Float8>(initMode, static_cast<Float8*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::BFloat8:
                    initArray<BFloat8>(initMode, static_cast<BFloat8*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Float8_fnuz:
                    initArray<Float8_fnuz>(initMode, static_cast<Float8_fnuz*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::BFloat8_fnuz:
                    initArray<BFloat8_fnuz>(
                        initMode, static_cast<BFloat8_fnuz*>(array), descriptor, tensorIndex);
                    break;
#ifndef _WIN32
                case rocisa::DataType::Float6:
                    initArray<Float6x32>(initMode, static_cast<Float6x32*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::BFloat6:
                    initArray<BFloat6x32>(initMode, static_cast<BFloat6x32*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Float4:
                    initArray<Float4x2>(initMode, static_cast<Float4x2*>(array), descriptor, tensorIndex);
                    break;
#endif // !_WIN32
                case rocisa::DataType::E8:
                    initArray<E8>(initMode, static_cast<E8*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::E5M3:
                    initArray<E5M3>(initMode, static_cast<E5M3*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Int64:
                case rocisa::DataType::XFloat32:
                case rocisa::DataType::ComplexFloat:
                    initArray<std::complex<float>>(initMode, static_cast<std::complex<float>*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::ComplexDouble:
                    initArray<std::complex<double>>(initMode, static_cast<std::complex<double>*>(array), descriptor, tensorIndex);
                    break;
                case rocisa::DataType::Int4:
                case rocisa::DataType::ComplexHalf:
                    initArray<ComplexHalf>(initMode, static_cast<ComplexHalf*>(array), descriptor);
                    break;
                case rocisa::DataType::ComplexBFloat16:
                    initArray<ComplexBFloat16>(initMode, static_cast<ComplexBFloat16*>(array), descriptor);
                    break;
                case rocisa::DataType::Int8x4:
                case rocisa::DataType::Count:
                case rocisa::DataType::Float8BFloat8:
                case rocisa::DataType::BFloat8Float8:
                case rocisa::DataType::Float8BFloat8_fnuz:
                case rocisa::DataType::BFloat8Float8_fnuz:
#ifdef _WIN32
                case rocisa::DataType::Float6:
                case rocisa::DataType::BFloat6:
                case rocisa::DataType::Float4:
#endif // _WIN32
                ;
                }
            }

            template <typename T>
            static inline T convertDoubleTo(double value);

            template <typename T>
            static T getValue(InitMode mode, double value = 0.0)
            {
                switch(mode)
                {
                case InitMode::Zero:
                    return getValue<T, InitMode::Zero>();
                case InitMode::One:
                    return getValue<T, InitMode::One>();
                case InitMode::Two:
                    return getValue<T, InitMode::Two>();
                case InitMode::Random:
                    return getValue<T, InitMode::Random>();
                case InitMode::RandomNarrow:
                    return getValue<T, InitMode::RandomNarrow>();
                case InitMode::NaN:
                    return getValue<T, InitMode::NaN>();
                case InitMode::Inf:
                    return getValue<T, InitMode::Inf>();
                case InitMode::BadInput:
                    return getValue<T, InitMode::BadInput>();
                case InitMode::BadOutput:
                    return getValue<T, InitMode::BadOutput>();
                case InitMode::NegOne:
                    return getValue<T, InitMode::NegOne>();
                case InitMode::Max:
                    return getValue<T, InitMode::Max>();
                case InitMode::DenormMin:
                    return getValue<T, InitMode::DenormMin>();
                case InitMode::DenormMax:
                    return getValue<T, InitMode::DenormMax>();
                case InitMode::RandomNegPosLimited:
                    return getValue<T, InitMode::RandomNegPosLimited>();
                case InitMode::Free:
                    return convertDoubleTo<T>(value);
                case InitMode::UniformLowPrecision:
                    return getValue<T, InitMode::UniformLowPrecision>();
                case InitMode::Maf1_0:
                    throw std::runtime_error("Maf1_0 is not supported for scalar values.");
                case InitMode::Maf2_0:
                case InitMode::Maf2_0UnitScale:
                    throw std::runtime_error("Maf2_0 is not supported for scalar values.");
                case InitMode::Maf2_1:
                    throw std::runtime_error("Maf2_1 is not supported for scalar values.");
                case InitMode::SerialIdx:
                case InitMode::SerialDim0:
                case InitMode::SerialDim1:
                case InitMode::Identity:
                case InitMode::TrigSin:
                case InitMode::TrigCos:
                case InitMode::TrigAbsSin:
                case InitMode::TrigAbsCos:
                case InitMode::TrigIndSin:
                case InitMode::TrigIndCos:
                case InitMode::TrigIndAbsSin:
                case InitMode::TrigIndAbsCos:
                case InitMode::Count:
                    throw std::runtime_error("Invalid InitMode.");
                }
            }

            template <typename T, InitMode Mode>
            static inline T getValue();

            template <typename T>
            static inline T ConvertTo(size_t i);

            template <typename T>
            static inline T getTrigValue(int idx, bool useCos, bool useAbs);

            template <typename T>
            static bool isBadInput(T value);

            template <typename T>
            static bool isBadOutput(T value);

            // Fills max buffer size
            template <typename T>
            void initArray(InitMode mode, T* array, size_t elements, size_t tensorIndex = 0)
            {
                switch(mode)
                {
                case InitMode::Zero:
                    initArray<T, InitMode::Zero>(array, elements);
                    break;
                case InitMode::One:
                    initArray<T, InitMode::One>(array, elements);
                    break;
                case InitMode::Two:
                    initArray<T, InitMode::Two>(array, elements);
                    break;
                case InitMode::Random:
                    initArray<T, InitMode::Random>(array, elements);
                    break;
                case InitMode::RandomNarrow:
                    initArray<T, InitMode::RandomNarrow>(array, elements);
                    break;
                case InitMode::NaN:
                    initArray<T, InitMode::NaN>(array, elements);
                    break;
                case InitMode::Inf:
                    initArray<T, InitMode::Inf>(array, elements);
                    break;
                case InitMode::BadInput:
                    initArray<T, InitMode::BadInput>(array, elements);
                    break;
                case InitMode::BadOutput:
                    initArray<T, InitMode::BadOutput>(array, elements);
                    break;
                case InitMode::NegOne:
                    initArray<T, InitMode::NegOne>(array, elements);
                    break;
                case InitMode::Max:
                    initArray<T, InitMode::Max>(array, elements);
                    break;
                case InitMode::DenormMin:
                    initArray<T, InitMode::DenormMin>(array, elements);
                    break;
                case InitMode::DenormMax:
                    initArray<T, InitMode::DenormMax>(array, elements);
                    break;
                case InitMode::RandomNegPosLimited:
                    initArray<T, InitMode::RandomNegPosLimited>(array, elements);
                    break;
                case InitMode::UniformLowPrecision:
                    initArray<T, InitMode::UniformLowPrecision>(array, elements);
                    break;
                case InitMode::Maf1_0:
                    initArrayMaf1_0<T>(array, {elements}, {1}, tensorIndex);
                    break;
                case InitMode::Maf2_0:
                case InitMode::Maf2_0UnitScale:
                    initArrayMaf2_0<T>(array, elements, tensorIndex);
                    break;
                case InitMode::Maf2_1:
                    initArrayMaf2_1<T>(array, elements, tensorIndex);
                    break;
                case InitMode::SerialIdx:
                    initArrayConvert<T>(array, elements);
                    break;
                case InitMode::Free:
                case InitMode::SerialDim0:
                case InitMode::SerialDim1:
                case InitMode::Identity:
                case InitMode::TrigSin:
                case InitMode::TrigCos:
                case InitMode::TrigAbsSin:
                case InitMode::TrigAbsCos:
                case InitMode::TrigIndSin:
                    initArrayTrig<T, false, false>(array, elements);
                    break;
                case InitMode::TrigIndCos:
                    initArrayTrig<T, true, false>(array, elements);
                    break;
                case InitMode::TrigIndAbsSin:
                    initArrayTrig<T, false, true>(array, elements);
                    break;
                case InitMode::TrigIndAbsCos:
                    initArrayTrig<T, true, true>(array, elements);
                    break;
                case InitMode::Count:
                    throw std::runtime_error("Invalid InitMode.");
                }
            }

            // For problem dependent data initialization
            template <typename T>
            void initArray(InitMode                mode,
                           T*                      array,
                           TensorDescriptor const& tensor,
                           size_t                  tensorIndex = 0)
            {
                switch(mode)
                {
                case InitMode::Zero:
                    initArray<T, InitMode::Zero>(array, tensor);
                    break;
                case InitMode::One:
                    initArray<T, InitMode::One>(array, tensor);
                    break;
                case InitMode::Two:
                    initArray<T, InitMode::Two>(array, tensor);
                    break;
                case InitMode::Random:
                    initArray<T, InitMode::Random>(array, tensor);
                    break;
                case InitMode::RandomNarrow:
                    initArray<T, InitMode::RandomNarrow>(array, tensor);
                    break;
                case InitMode::NaN:
                    initArray<T, InitMode::NaN>(array, tensor);
                    break;
                case InitMode::Inf:
                    initArray<T, InitMode::Inf>(array, tensor);
                    break;
                case InitMode::BadInput:
                    initArray<T, InitMode::BadInput>(array, tensor);
                    break;
                case InitMode::BadOutput:
                    initArray<T, InitMode::BadOutput>(array, tensor);
                    break;
                case InitMode::NegOne:
                    initArray<T, InitMode::NegOne>(array, tensor);
                    break;
                case InitMode::Max:
                    initArray<T, InitMode::Max>(array, tensor);
                    break;
                case InitMode::DenormMin:
                    initArray<T, InitMode::DenormMin>(array, tensor);
                    break;
                case InitMode::DenormMax:
                    initArray<T, InitMode::DenormMax>(array, tensor);
                    break;
                case InitMode::SerialIdx:
                    initArraySerialIdx<T>(array, tensor);
                    break;
                case InitMode::SerialDim0:
                    initArraySerialDim<T>(array, 0, tensor);
                    break;
                case InitMode::SerialDim1:
                    initArraySerialDim<T>(array, 1, tensor);
                    break;
                case InitMode::Identity:
                    initArrayIdentity<T>(array, tensor);
                    break;
                case InitMode::TrigSin:
                    initArrayTrig<T, false, false>(array, tensor);
                    break;
                case InitMode::TrigCos:
                    initArrayTrig<T, true, false>(array, tensor);
                    break;
                case InitMode::TrigAbsSin:
                    initArrayTrig<T, false, true>(array, tensor);
                    break;
                case InitMode::TrigAbsCos:
                    initArrayTrig<T, true, true>(array, tensor);
                    break;
                case InitMode::TrigIndSin:
                    initArrayTrig<T, false, false>(array, tensor);
                    break;
                case InitMode::TrigIndCos:
                    initArrayTrig<T, true, false>(array, tensor);
                    break;
                case InitMode::TrigIndAbsSin:
                    initArrayTrig<T, false, true>(array, tensor);
                    break;
                case InitMode::TrigIndAbsCos:
                    initArrayTrig<T, true, true>(array, tensor);
                    break;
                case InitMode::RandomNegPosLimited:
                    initArray<T, InitMode::RandomNegPosLimited>(array, tensor);
                    break;
                case InitMode::UniformLowPrecision:
                    initArray<T, InitMode::UniformLowPrecision>(array, tensor);
                    break;
                case InitMode::Maf1_0:
                    initArrayMaf1_0<T>(array, tensor.sizes(), tensor.strides(), tensorIndex);
                    break;
                case InitMode::Maf2_0:
                case InitMode::Maf2_0UnitScale:
                    initArrayMaf2_0<T>(array, tensor.totalAllocatedElements(), tensorIndex);
                    break;
                case InitMode::Maf2_1:
                    initArrayMaf2_1<T>(array, tensor.totalAllocatedElements(), tensorIndex);
                    break;
                case InitMode::Free:
                case InitMode::Count:
                    throw std::runtime_error("Invalid InitMode.");
                }
            }

            // OpenMP chunk size in loop iterations. Dynamic scheduling lets threads take another
            // chunk when they finish, reducing delays from a busy core. Trig, Serial and Identity
            // values depend only on the element index. A loop of at most one chunk runs on one
            // thread in element order; with multiple threads, larger loops draw from shared
            // generators (rand(), rocm_random) in thread-timing order. srand controls only rand();
            // rocm_random has a separate default-seeded engine, and per-thread generators seeded
            // from std::random_device remain nondeterministic.
            // 4096 was the fastest chunk, or within noise of it, from 64K to 16M
            // elements on 25 threads, with and without a busy core.
            static constexpr size_t initLoopChunk = 4096;

            template <typename T, InitMode Mode>
            static void initArray(T* array, size_t elements)
            {
                const size_t numPacks = elements / TypeInfo<T>::Packing;
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array) firstprivate(numPacks)
                for(size_t i = 0; i < numPacks; i++)
                {
                    array[i] = getValue<T, Mode>();
                }
            }

            // Maf1_0 is closed-form, so nothing is seeded. Element coord of the tensor gets
            // idx = coord[0] + coord[1]*sizes[0] + coord[2]*sizes[0]*sizes[1] + ... (the logical
            // index, so i + j*rows + b*rows*cols for a matrix; stride padding is skipped and left
            // untouched) and is stored at sum(coord[d] * strides[d]). A gets sin(idx), ScaleA and
            // ScaleB get the MAF1.0 scale factor 0.5, and every other tensor gets cos(idx). A
            // zero-stride (broadcast) dimension is filled from its coordinate 0 only, so shared
            // storage is written once, with the first batch's values, as in hipBLASLt's maf1_0.
            template <typename T>
            static void initArrayMaf1_0(T*                         array,
                                        std::vector<size_t> const& sizes,
                                        std::vector<size_t> const& strides,
                                        size_t                     tensorIndex)
            {
                if constexpr(std::is_same_v<T, double> || std::is_same_v<T, float>
                             || std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>
                             || std::is_same_v<T, Float8> || std::is_same_v<T, BFloat8>
                             || std::is_same_v<T, Float8_fnuz> || std::is_same_v<T, BFloat8_fnuz>)
                {
                    bool const isScale = tensorIndex == ContractionProblemGemm::TENSOR::SCALEA
                                         || tensorIndex == ContractionProblemGemm::TENSOR::SCALEB;
                    bool const   useCos = tensorIndex != ContractionProblemGemm::TENSOR::A;
                    size_t const count  = CoordCount(sizes.begin(), sizes.end());
                    // Nonzero strides that overlap (in stride order, a stride below the span of
                    // the smaller ones, e.g. sizes {3, 4, 2} with strides {1, 3, 6}) map several
                    // indices to one element. Fill those serially in logical order so the last
                    // index wins every time, as hipBLASLt's maf1_0 fill does.
                    std::vector<std::pair<size_t, size_t>> dims; // (stride, size)
                    for(size_t d = 0; d < sizes.size(); d++)
                        if(sizes[d] > 1 && strides[d] != 0)
                            dims.emplace_back(strides[d], sizes[d]);
                    std::sort(dims.begin(), dims.end());
                    bool   overlap = false;
                    size_t span    = 1;
                    for(auto const& [stride, size] : dims)
                    {
                        overlap = overlap || stride < span;
                        span    = std::max(span, stride * size);
                    }
#pragma omp parallel for schedule(static) if(!overlap)
                    for(size_t idx = 0; idx < count; idx++)
                    {
                        size_t offset    = 0;
                        size_t rest      = idx;
                        bool   broadcast = false;
                        for(size_t d = 0; d < sizes.size(); d++)
                        {
                            size_t const c = rest % sizes[d];
                            broadcast      = broadcast || (strides[d] == 0 && c != 0);
                            offset += c * strides[d];
                            rest /= sizes[d];
                        }
                        if(broadcast)
                            continue;
                        double const x = static_cast<double>(idx);
                        array[offset]  = roundMaf1_0<T>(isScale  ? 0.5
                                                       : useCos ? std::cos(x)
                                                                : std::sin(x));
                    }
                }
                else
                {
                    throw std::runtime_error(
                        "Maf1_0 init is not supported for this data type yet.");
                }
            }

            // Rounds once from double to nearest even, saturating finite values to the largest
            // finite one (Float, Half and the FP8 types convert straight from double). The
            // BFloat16 constructor rounds to float first, so BFloat16 rounds the double to its 8
            // significant bits here and converts the exact result.
            template <typename T>
            static T roundMaf1_0(double v)
            {
                if constexpr(std::is_same_v<T, BFloat16>)
                {
                    int e = 0;
                    std::frexp(v, &e); // |v| < 2^e
                    // ULP of the BF16 value: 2^(e-8), but not below the subnormal ULP 2^-133.
                    int const    q       = std::max(e - 8, -133);
                    double const r       = std::ldexp(std::nearbyint(std::ldexp(v, -q)), q);
                    double const maxBf16 = std::ldexp(255.0, 120); // 0x7F7F
                    return static_cast<BFloat16>(
                        static_cast<float>(std::clamp(r, -maxBf16, maxBf16)));
                }
                else
                {
                    return static_cast<T>(v);
                }
            }

            // Maf2_0 seeding mirrors mxDataGenerator (DataGenerator.hpp) so data is reproducible:
            // one std::mt19937 per OpenMP thread seeded seed + tid, using
            // min(32, omp_get_max_threads()) threads that each fill a contiguous chunk. Each tensor
            // and pointer-array batch gets its own seed range, seed + 32 * seedIndex with seedIndex
            // = tensorIndex + 3 * batch (batch 0 when strided), matching hipBLASLt's maf2_0.
            template <typename T>
            static void initArrayMaf2_0(T* array, size_t elements, size_t seedIndex)
            {
                // Draws in double and rounds each draw once to nearest even (roundMaf1_0; FP8
                // saturates finite values to the largest finite one).
                if constexpr(std::is_same_v<T, double> || std::is_same_v<T, float>
                             || std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>
                             || std::is_same_v<T, Float8> || std::is_same_v<T, BFloat8>
                             || std::is_same_v<T, Float8_fnuz> || std::is_same_v<T, BFloat8_fnuz>)
                {
                    constexpr uint32_t baseSeed = 1713573849u; // generateMXInput's fixed seed
                    constexpr int      maxThreads = 32;
                    const uint32_t     seed
                        = baseSeed + maxThreads * static_cast<uint32_t>(seedIndex);
                    const int numThreads = std::min(maxThreads, omp_get_max_threads());
#pragma omp parallel num_threads(numThreads)
                    {
                        std::mt19937 gen(seed + static_cast<uint32_t>(omp_get_thread_num()));
                        std::normal_distribution<double> dist(0.0, 1.0);
#pragma omp for schedule(static)
                        for(size_t i = 0; i < elements; i++)
                            array[i] = roundMaf1_0<T>(dist(gen));
                    }
                }
                else
                {
                    throw std::runtime_error(
                        "Maf2_0 init is not supported for this data type yet.");
                }
            }

            // Maf2_1 draws U[-1, 1] with Maf2_0's seeding scheme from its own base, 2^30 above
            // Maf2_0's (as hipBLASLt's maf2_1), so the two never share a stream. Each draw is made
            // in double and rounded once to T (roundMaf1_0), as in initArrayMaf2_0.
            template <typename T>
            static void initArrayMaf2_1(T* array, size_t elements, size_t tensorIndex)
            {
                if constexpr(std::is_same_v<T, double> || std::is_same_v<T, float>
                             || std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>
                             || std::is_same_v<T, Float8> || std::is_same_v<T, BFloat8>
                             || std::is_same_v<T, Float8_fnuz> || std::is_same_v<T, BFloat8_fnuz>)
                {
                    constexpr uint32_t baseSeed   = 1713573849u + 0x40000000u;
                    constexpr int      maxThreads = 32;
                    const uint32_t     seed
                        = baseSeed + maxThreads * static_cast<uint32_t>(tensorIndex);
                    const int numThreads = std::min(maxThreads, omp_get_max_threads());
#pragma omp parallel num_threads(numThreads)
                    {
                        std::mt19937 gen(seed + static_cast<uint32_t>(omp_get_thread_num()));
                        std::uniform_real_distribution<double> dist(-1.0, 1.0);
#pragma omp for schedule(static)
                        for(size_t i = 0; i < elements; i++)
                            array[i] = roundMaf1_0<T>(dist(gen));
                    }
                }
                else
                {
                    throw std::runtime_error(
                        "Maf2_1 init is not supported for this data type yet.");
                }
            }

            template <typename T>
            static void initArrayConvert(T* array, size_t elements)
            {
                const size_t numPacks = elements / TypeInfo<T>::Packing;
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array) firstprivate(numPacks)
                for(size_t i = 0; i < numPacks; i++)
                {
                    array[i] = ConvertTo<T>(i);
                }
            }

            template <typename T, InitMode Mode>
            void initArray(T* array, TensorDescriptor const& tensor)
            {
                size_t elements = tensor.totalAllocatedElements();
                initArray<T, Mode>(array, elements);
            }

            template <typename T>
            static void initArraySerialIdx(T* array, TensorDescriptor const& tensor)
            {
                const auto& sizes = tensor.sizes();
                const auto  count = CoordCount(sizes.begin(), sizes.end());
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array, tensor, sizes, count)
                for(size_t idx = 0; idx < count; idx += TypeInfo<T>::Packing)
                {
                    std::vector<size_t> coord(tensor.dimensions(), 0);
                    CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
                    size_t tensorIndex = tensor.index(coord) / TypeInfo<T>::Packing;
                    array[tensorIndex] = ConvertTo<T>(idx);
                }
            }

            template <typename T>
            static void initArraySerialDim(T* array, int dim, TensorDescriptor const& tensor)
            {
                const auto& sizes = tensor.sizes();
                const auto  count = CoordCount(sizes.begin(), sizes.end());
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array, tensor, sizes, count, dim)
                for(size_t idx = 0; idx < count; idx += TypeInfo<T>::Packing)
                {
                    std::vector<size_t> coord(tensor.dimensions(), 0);
                    CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
                    size_t tensorIndex = tensor.index(coord) / TypeInfo<T>::Packing;
                    array[tensorIndex] = ConvertTo<T>(coord[dim]);
                }
            }

            template <>
            void initArraySerialDim<Half>(Half* array, int dim, TensorDescriptor const& tensor)
            {
                const auto& sizes = tensor.sizes();
                const auto  count = CoordCount(sizes.begin(), sizes.end());
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array, tensor, sizes, count, dim)
                for(size_t idx = 0; idx < count; idx++)
                {
                    union
                    {
                        uint16_t bits;
                        Half     value;
                    } x;
                    std::vector<size_t> coord(tensor.dimensions(), 0);
                    CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
                    x.bits                     = static_cast<uint16_t>(coord[dim]);
                    array[tensor.index(coord)] = x.value;
                }
            }

            template <typename T>
            static void initArrayIdentity(T* array, TensorDescriptor const& tensor)
            {
                const auto& sizes = tensor.sizes();
                const auto  count = CoordCount(sizes.begin(), sizes.end());
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array, tensor, sizes, count)
                for(size_t idx = 0; idx < count; idx += TypeInfo<T>::Packing)
                {
                    std::vector<size_t> coord(tensor.dimensions(), 0);
                    CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
                    size_t tensorIndex = tensor.index(coord) / TypeInfo<T>::Packing;
                    array[tensorIndex] = ConvertTo<T>(coord[0] == coord[1] ? 1 : 0);
                }
            }

            // The value of each element depends only on its logical (column-major) index idx.
            // With the default (packed) strides idx is also the element's offset in the array,
            // so the flat loop below is used; other strides map idx to an offset through its
            // coordinate.
            // A zero-stride (broadcast) dimension is filled from its coordinate 0 only, so shared
            // storage is written once rather than raced by elements with different values.
            template <typename T, bool useCos, bool useAbs>
            static void initArrayTrig(T* array, TensorDescriptor const& tensor)
            {
                const auto& sizes   = tensor.sizes();
                const auto& strides = tensor.strides();
                const auto  count   = CoordCount(sizes.begin(), sizes.end());

                bool   packed       = true;
                size_t packedStride = 1;
                for(size_t d = 0; d < sizes.size(); d++)
                {
                    packed = packed && strides[d] == packedStride;
                    packedStride *= sizes[d];
                }
                if(packed)
                {
                    initArrayTrig<T, useCos, useAbs>(array, count);
                    return;
                }

#pragma omp parallel shared(array, tensor, sizes, strides, count)
                {
                    std::vector<size_t> coord(tensor.dimensions(), 0);
#pragma omp for schedule(dynamic, initLoopChunk)
                    for(size_t idx = 0; idx < count; idx += TypeInfo<T>::Packing)
                    {
                        CoordNumbered(idx, coord.begin(), coord.end(), sizes.begin(), sizes.end());
                        bool broadcast = false;
                        for(size_t d = 0; d < coord.size(); d++)
                            broadcast = broadcast || (strides[d] == 0 && coord[d] != 0);
                        if(broadcast)
                            continue;
                        size_t tensorIndex = tensor.index(coord) / TypeInfo<T>::Packing;
                        array[tensorIndex] = getTrigValue<T>(idx, useCos, useAbs);
                    }
                }
            }

            template <typename T, bool useCos, bool useAbs>
            static void initArrayTrig(T* array, size_t elements)
            {
#pragma omp parallel for schedule(dynamic, initLoopChunk) shared(array) firstprivate(elements)
                for(size_t i = 0; i < elements; i += TypeInfo<T>::Packing)
                {
                    array[i / TypeInfo<T>::Packing] = getTrigValue<T>(i, useCos, useAbs);
                }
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
                ContractionProblem* current = problem;
                if(m_sliceFactory)
                    current = m_sliceFactory->sliceProblem(problem, m_sliceDevice);
                m_currentGemmProblem
                    = dynamic_cast<ContractionProblemGemm const*>(current);
                m_currentSolution          = nullptr;
                m_mxPreswizzleMiK          = -1;
                m_cpuInputsReadyForProblem   = false;
                m_gpuSwizzledReadyForProblem = false;
                m_gpuMxScaleFormat           = -1;
                m_gpuSwizzlePadTo64          = true;
                m_activeRotatingSlots        = 0;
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
                    // Re-copy with the bounds-check layout the CPU reference pointers expect. Only
                    // when the inputs were rewritten: the reference is then recomputed (input
                    // epoch), whereas copyInputs would also overwrite the reference result in D.
                    if(regenerated && !m_cpuPtrs.empty())
                    {
                        ScopedTimer cpuSyncTimer("pre_solution_mx_cpu_sync_after_regen");
                        std::vector<void**> bPtr;
                        copyInputs(m_cpuPtrs,
                                   bPtr,
                                   m_maxElements,
                                   m_groupedOffsets,
                                   *m_currentGemmProblem,
                                   hipMemcpyHostToHost);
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
            // tensor's batch sizes, strides and element size.
            struct BatchedPointersKey
            {
                uint8_t*            base = nullptr;
                std::vector<size_t> batchSizes;
                std::vector<size_t> batchStrides;
                size_t              elementBytes = 0;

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
            }

            void initializeGPUBatchedInputs(ContractionProblemGemm const& problem);

            // The start pointer of each batch of the tensor described by key.
            static std::vector<uint8_t*> batchedPointers(BatchedPointersKey const& key);

            // Uploads to p.gpuInput.batch the start pointer of each batch of `tensor`, whose
            // batch 0 starts at `base`, unless p.gpuBatchKey says it already holds them (then,
            // with m_verifyUploadSkip, reads them back and throws if they differ).
            void uploadBatchedPointers(PristineUnit&              p,
                                       uint8_t*                   base,
                                       TensorDescriptor const&    tensor,
                                       std::vector<size_t> const& batchIdx);

            void initializeCPUInputs(ContractionProblemGroupedGemm const& problem);
            void initializeCPUInputs(ContractionProblemGemm const& problem);

            void initializeConstantInputs(ContractionProblemGemm const& problem);

            void initializeMXData(ContractionProblemGemm const& problem);

            // initArray for tensor i of problem. In pointer-array batch mode Maf2_0 and Maf2_1 fill
            // A, B and C one batch at a time with seed index i + 3 * batch, as hipBLASLt does.
            void initProblemTensor(ContractionProblemGemm const& problem,
                                   rocisa::DataType              dataType,
                                   InitMode                      initMode,
                                   void*                         array,
                                   size_t                        i);

            void initNonMXSideWithMXGenerator(int                     dataTensorEnum,
                                              int                     scaleTensorEnum,
                                              TensorDescriptor const& dataDesc,
                                              bool                    transposed,
                                              bool                    isMatrixA);

            // True when swizzled MX scales depend on the solution.
            bool needsSolutionDependentMXPreswizzle(
                ContractionProblemGemm const& problem,
                ContractionSolution const*    solution) const
            {
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
                return isMXProblem(problem) && m_mxScaleFormat > 0
                       && m_mxScaleLayout == MXScaleLayout::GFX950
                       && solution != nullptr
                       && solution->problemType.mxScaleFormat == 1;
#else
                (void)problem;
                (void)solution;
                return false;
#endif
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
            bool m_gpuInit = false;

            std::shared_ptr<ProblemInputs> m_cachedGPUInputs;

            size_t m_maxBatch;

            size_t m_workspaceSize;

            bool m_stridedBatched;

            int    m_sparse;
            size_t m_aMaxLogicalElements; //for sparse

            bool m_cEqualsD;

            ActivationType m_activationType;

            int m_elementsToValidate = 0;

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

            ContractionSolution const*  m_currentSolution   = nullptr;
            ContractionProblemGemm const* m_currentGemmProblem = nullptr;
            int                           m_mxPreswizzleMiK          = -1;
            bool                          m_cpuInputsReadyForProblem = false;
            // Per-problem (not client-lifetime) latch for the needSwizzle/needMXSwizzle
            // fast-path reuse below: m_gpuInit never resets across problems, so without
            // this a later, different problem would wrongly reuse an earlier problem's
            // stale swizzled GPU buffers on its very first prepareGPUInputs() call.
            bool                          m_gpuSwizzledReadyForProblem = false;
            // The mxScaleFormat that the slow path last populated into
            // gpuInput.current. If the next solution requests a different
            // format, the fast path must be skipped so copySwizzledToGPUBuffer
            // can upload the correct layout.
            int                           m_gpuMxScaleFormat           = -1;
            // The swizzledKPadsTo64Bytes value the slow path last used for
            // tensor swizzle (swizzleTensorA/B). If the next solution's
            // useSubtileImpl changes the padding (32 B vs 64 B for Float4),
            // the fast path must be skipped so copySwizzledToGPUBuffer
            // can restage with the correct layout.
            bool                          m_gpuSwizzlePadTo64          = true;

            // Number of active rotating output slots for the current problem,
            // set by prepareRotatingGPUOutput(). 0 or 1 means only slot 0
            // exists; the fast path's resetOutput handles that. >1 means extra
            // slots that the slow path must reset when validation is on.
            size_t                        m_activeRotatingSlots        = 0;

            // Per-instance tensor-swizzle staging cache. Keys include the input
            // epoch so a geometry revisit with regenerated source data is a miss.
            // Instance-scoped (not thread-local) so split-device instances don't
            // contaminate each other. Cleared in preProblem() when source data
            // may change. The GPU fast path skips copySwizzledToGPUBuffer()
            // entirely; this cache provides within-problem reuse on the slow path
            // (e.g. gfx950 MX, where the fast path is excluded).
            using SwizzleCacheKey = std::tuple<size_t, InputEpoch, uint8_t,
                                               uint64_t, uint64_t, uint64_t,
                                               uint64_t, uint64_t, uint64_t>;
            using SwizzleCacheVal = ::Tensor::Manipulation::Tensor;
            std::map<SwizzleCacheKey, SwizzleCacheVal> m_swizzleCache;

            // True when this device swizzles MX scales (gfx950 or gfx1250 layout).
            bool mxScalesSwizzledByArch() const
            {
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
                return m_mxScaleLayout == MXScaleLayout::GFX1250
                       || m_mxScaleLayout == MXScaleLayout::GFX950;
#else
                return false;
#endif
            }

            int m_mxScaleFormat = 0;
            /// A/B data source. -1: mxDataGenerator for MX inputs only. 1: mxDataGenerator
            /// for A/B, MX or not (non-MX A/B must be FP8/BF8). 0: initArray for A/B, MX or not, with
            /// MX scales from init-mx-a/b (MX FP8/BF8/FP4 data). 1 and 0 give F8 and MXF8
            /// runs identical A/B bytes.
            int m_mxDataGenerator = -1;
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
            MXScaleLayout m_mxScaleLayout = MXScaleLayout::None;
#endif
            // Set by initializeMXData when a preswizzled scale was uploaded
            // straight into gpuInput.valid (i.e. copySwizzledToGPUBuffer can
            // hand back gpuInput.valid as-is rather than re-swizzling).
            bool m_mxPreswizzledA = false;
            bool m_mxPreswizzledB = false;

            // Scale descriptor most recently swizzled into gpuInput.valid, per
            // tensor index. The MX equivalent of m_swizzleCache.
            std::map<size_t, TensorDescriptor> m_mxSwizzledDescriptor;
            InputEpoch                         m_inputEpoch = 0;

            // Debug mode (--verify-upload-skip / TENSILELITE_VERIFY_UPLOAD_SKIP=1): every upload
            // skipped by uploadValidToGPU is checked against the host data, every one skipped by
            // uploadBatchedPointers against the pointers it would upload.
            bool   m_verifyUploadSkip            = false;
            size_t m_verifiedUploadSkips         = 0;
            size_t m_verifiedBatchedPointerSkips = 0;
        };

        template <>
        inline float DataInitialization::getValue<float, InitMode::Zero>()
        {
            return 0.0f;
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::One>()
        {
            return 1.0f;
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::Two>()
        {
            return 2.0f;
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::NegOne>()
        {
            return -1.0f;
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::Max>()
        {
            return std::numeric_limits<float>::max();
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::DenormMin>()
        {
            return std::numeric_limits<float>::denorm_min();
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::DenormMax>()
        {
            union
            {
                uint32_t bits;
                float    value;
            } x;

            x.bits = 0x007FFFFF;
            return x.value;
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::NaN>()
        {
            return std::numeric_limits<float>::quiet_NaN();
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::Inf>()
        {
            return std::numeric_limits<float>::infinity();
        }

        template <>
        inline float DataInitialization::getValue<float, InitMode::Random>()
        {
            return static_cast<float>((getThreadLocalRandInt() % 201) - 100);
        }

        template <>
        inline float DataInitialization::getValue<float, InitMode::BadInput>()
        {
            return getValue<float, InitMode::NaN>();
        }
        template <>
        inline float DataInitialization::getValue<float, InitMode::BadOutput>()
        {
            return getValue<float, InitMode::Inf>();
        }

        template <>
        inline double DataInitialization::getValue<double, InitMode::Zero>()
        {
            return 0.0;
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::One>()
        {
            return 1.0;
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::Two>()
        {
            return 2.0;
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::NegOne>()
        {
            return -1.0;
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::Max>()
        {
            return std::numeric_limits<double>::max();
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::DenormMin>()
        {
            return std::numeric_limits<double>::denorm_min();
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::DenormMax>()
        {
            union
            {
                uint64_t bits;
                double   value;
            } x;

            x.bits = 0x000FFFFFFFFFFFFF;
            return x.value;
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::NaN>()
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::Inf>()
        {
            return std::numeric_limits<double>::infinity();
        }

        template <>
        inline double DataInitialization::getValue<double, InitMode::Random>()
        {
            return static_cast<double>((getThreadLocalRandInt() % 2001) - 1000);
        }

        template <>
        inline double DataInitialization::getValue<double, InitMode::BadInput>()
        {
            return getValue<double, InitMode::NaN>();
        }
        template <>
        inline double DataInitialization::getValue<double, InitMode::BadOutput>()
        {
            return getValue<double, InitMode::Inf>();
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::Zero>()
        {
            return std::complex<float>(0.0f, 0.0f);
        }
        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::One>()
        {
            return std::complex<float>(1.0f, 0.0f);
        }
        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::Two>()
        {
            return std::complex<float>(2.0f, 0.0f);
        }
        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::NegOne>()
        {
            return std::complex<float>(-1.0f, 0.0f);
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::Max>()
        {
            return std::complex<float>(std::numeric_limits<float>::max(),
                                       std::numeric_limits<float>::max());
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::DenormMin>()
        {
            return std::complex<float>(std::numeric_limits<float>::denorm_min(),
                                       std::numeric_limits<float>::denorm_min());
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::DenormMax>()
        {
            union
            {
                uint32_t bits;
                float    value;
            } x;

            x.bits = 0x007FFFFF;
            return std::complex<float>(x.value, x.value);
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::NaN>()
        {
            return std::complex<float>(std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::quiet_NaN());
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::Inf>()
        {
            return std::complex<float>(std::numeric_limits<float>::infinity(),
                                       std::numeric_limits<float>::infinity());
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::Random>()
        {
            return std::complex<float>(getValue<float, InitMode::Random>(),
                                       getValue<float, InitMode::Random>());
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::BadInput>()
        {
            return getValue<std::complex<float>, InitMode::NaN>();
        }
        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::BadOutput>()
        {
            return getValue<std::complex<float>, InitMode::Inf>();
        }

        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::Zero>()
        {
            return std::complex<double>(0.0, 0.0);
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::One>()
        {
            return std::complex<double>(1.0, 0.0);
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::Two>()
        {
            return std::complex<double>(2.0, 0.0);
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::NegOne>()
        {
            return std::complex<double>(-1.0, 0.0);
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::Max>()
        {
            return std::complex<double>(std::numeric_limits<double>::max(),
                                        std::numeric_limits<double>::max());
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::DenormMin>()
        {
            return std::complex<double>(std::numeric_limits<double>::denorm_min(),
                                        std::numeric_limits<double>::denorm_min());
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::DenormMax>()
        {
            union
            {
                uint64_t bits;
                double   value;
            } x;

            x.bits = 0x000FFFFFFFFFFFFF;
            return std::complex<double>(x.value, x.value);
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::NaN>()
        {
            return std::complex<double>(std::numeric_limits<double>::quiet_NaN(),
                                        std::numeric_limits<double>::quiet_NaN());
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::Inf>()
        {
            return std::complex<double>(std::numeric_limits<double>::infinity(),
                                        std::numeric_limits<double>::infinity());
        }

        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::Random>()
        {
            return std::complex<double>(getValue<double, InitMode::Random>(),
                                        getValue<double, InitMode::Random>());
        }

        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::BadInput>()
        {
            return getValue<std::complex<double>, InitMode::NaN>();
        }
        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::BadOutput>()
        {
            return getValue<std::complex<double>, InitMode::Inf>();
        }

        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::Zero>()
        {
            return 0;
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::One>()
        {
            return 1;
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::Two>()
        {
            return 2;
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::NegOne>()
        {
            return -1;
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::Max>()
        {
            return std::numeric_limits<int32_t>::max();
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::DenormMin>()
        {
            throw std::runtime_error("DenormMin not available for int32_t.");
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::DenormMax>()
        {
            throw std::runtime_error("DenormMax not available for int32_t.");
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::NaN>()
        {
            throw std::runtime_error("NaN not available for int32_t.");
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for int32_t.");
        }

        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::Random>()
        {
            return getThreadLocalRandInt() % 7 - 3;
        }

        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::BadInput>()
        {
            return std::numeric_limits<int32_t>::max();
        }
        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::BadOutput>()
        {
            return std::numeric_limits<int32_t>::min();
        }

        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::Zero>()
        {
            return Int8x4{0, 0, 0, 0};
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::One>()
        {
            return Int8x4{1, 1, 1, 1};
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::Two>()
        {
            return Int8x4{2, 2, 2, 2};
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::NegOne>()
        {
            return Int8x4{-1, -1, -1, -1};
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::Max>()
        {
            return Int8x4{127, 127, 127, 127};
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::DenormMin>()
        {
            throw std::runtime_error("DenormMin not available for Int8x4.");
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::DenormMax>()
        {
            throw std::runtime_error("DenormMax not available for Int8x4.");
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::NaN>()
        {
            throw std::runtime_error("NaN not available for Int8x4.");
        }
        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for Int8x4.");
        }

        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::Random>()
        {
            return Int8x4{static_cast<int8_t>((getThreadLocalRandInt() % 7) - 3),
                          static_cast<int8_t>((getThreadLocalRandInt() % 7) - 3),
                          static_cast<int8_t>((getThreadLocalRandInt() % 7) - 3),
                          static_cast<int8_t>((getThreadLocalRandInt() % 7) - 3)};
        }

        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::BadInput>()
        {
            auto val = std::numeric_limits<int8_t>::max();
            return Int8x4{val, val, val, val};
        }

        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::BadOutput>()
        {
            auto val = std::numeric_limits<int8_t>::min();
            return Int8x4{val, val, val, val};
        }

        template <>
        inline Half DataInitialization::getValue<Half, InitMode::Zero>()
        {
            return static_cast<Half>(0);
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::One>()
        {
            return static_cast<Half>(1);
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::Two>()
        {
            return static_cast<Half>(2);
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::NegOne>()
        {
            return static_cast<Half>(-1);
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::Max>()
        {
            return static_cast<Half>(65504.0);
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::DenormMin>()
        {
            union
            {
                uint16_t bits;
                Half     value;
            } x;

            x.bits = 0x0001;
            return x.value;
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::DenormMax>()
        {
            union
            {
                uint16_t bits;
                Half     value;
            } x;

            x.bits = 0x03FF;
            return x.value;
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::NaN>()
        {
            union
            {
                uint16_t bits;
                Half     value;
            } x;

            x.bits = 0xFFFF;
            return x.value;
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::Inf>()
        {
            union
            {
                uint16_t bits;
                Half     value;
            } x;

            x.bits = 0x7C00;
            return x.value;
        }

        template <>
        inline Half DataInitialization::getValue<Half, InitMode::Random>()
        {
            return static_cast<Half>((getThreadLocalRandInt() % 7) - 3);
        }

        template <>
        inline Half DataInitialization::getValue<Half, InitMode::BadInput>()
        {
            return getValue<Half, InitMode::NaN>();
        }
        template <>
        inline Half DataInitialization::getValue<Half, InitMode::BadOutput>()
        {
            return getValue<Half, InitMode::Inf>();
        }

        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::Zero>()
        {
            return static_cast<BFloat16>(0);
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::One>()
        {
            return static_cast<BFloat16>(1);
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::Two>()
        {
            return static_cast<BFloat16>(2);
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::NegOne>()
        {
            return static_cast<BFloat16>(-1);
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::Max>()
        {
            return static_cast<BFloat16>(DataInitialization::getValue<float, InitMode::Max>());
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::DenormMin>()
        {
            BFloat16 bf16;
            bf16.data = 0x0001;
            return bf16;
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::DenormMax>()
        {
            BFloat16 bf16;
            bf16.data = 0x007F;
            return bf16;
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::NaN>()
        {
            return static_cast<BFloat16>(std::numeric_limits<float>::quiet_NaN());
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::Inf>()
        {
            return static_cast<BFloat16>(std::numeric_limits<float>::infinity());
        }

        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::Random>()
        {
            return static_cast<BFloat16>((getThreadLocalRandInt() % 7) - 3);
        }

        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::BadInput>()
        {
            return getValue<BFloat16, InitMode::NaN>();
        }
        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::BadOutput>()
        {
            return getValue<BFloat16, InitMode::Inf>();
        }

        // Float8 OCP E4M3
        // NOTE: f8/bf8 has special overloading with unit8_t, so using float val and downcast it to f8/bf8 here
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::Zero>()
        {
            return static_cast<Float8>(0.0f);
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::One>()
        {
            return static_cast<Float8>(1.0f);
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::Two>()
        {
            return static_cast<Float8>(2.0f);
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::NegOne>()
        {
            return static_cast<Float8>(-1.0f);
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::Max>()
        {
            // NOTE: sign=0 exp=1111, mantissa=110.. bit pattern : 0x7E
            union
            {
                uint8_t bits;
                Float8  value;
            } x;

            x.bits = 0x7E;
            return x.value;
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::DenormMin>()
        {
            // NOTE: sign=0 exp=0000, mantissa=001.. bit pattern : 0x01
            //return static_cast<Float8>(0.0009765625f);
            union
            {
                uint8_t bits;
                Float8  value;
            } x;

            x.bits = 0x01;
            return x.value;
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::DenormMax>()
        {
            // NOTE: sign=0 exp=0000, mantissa=111.. bit pattern : 0x07
            union
            {
                uint8_t bits;
                Float8  value;
            } x;

            x.bits = 0x07;
            return x.value;
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::NaN>()
        {
            {
                union
                {
                    uint8_t bits;
                    Float8  value;
                } x;

                x.bits = 0x7F; // positive NaN = 0 1111 111
                return x.value;
            }
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::Inf>()
        {
            {
                union
                {
                    uint8_t bits;
                    Float8  value;
                } x;

                x.bits = 0x7F; // no inf in ocp fp8! returning NaN
                return x.value;
            }
        }

        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::Random>()
        {
            return static_cast<Float8>((float)((getThreadLocalRandInt() % 7) - 3));
        }

        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::BadInput>()
        {
            return getValue<Float8, InitMode::NaN>();
        }
        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::BadOutput>()
        {
            return getValue<Float8, InitMode::Inf>();
        }

        // BFloat8 OCPFP8 E5M2
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::Zero>()
        {
            return static_cast<BFloat8>(0.0f);
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::One>()
        {
            return static_cast<BFloat8>(1.0f);
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::Two>()
        {
            return static_cast<BFloat8>(2.0f);
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::NegOne>()
        {
            return static_cast<BFloat8>(-1.0f);
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::NaN>()
        {
            {
                union
                {
                    uint8_t bits;
                    BFloat8 value;
                } x;

                x.bits = 0x7F; // positive NaN
                return x.value;
            }
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::Inf>()
        {
            {
                union
                {
                    uint8_t bits;
                    BFloat8 value;
                } x;

                x.bits = 0x7C; // 0111 1100
                return x.value;
            }
        }

        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::Random>()
        {
            return static_cast<BFloat8>((float)((getThreadLocalRandInt() % 7) - 3));
        }

        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::BadInput>()
        {
            return getValue<BFloat8, InitMode::NaN>();
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::BadOutput>()
        {
            return getValue<BFloat8, InitMode::Inf>();
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::Max>()
        {
            union
            {
                uint8_t bits;
                BFloat8 value;
            } x;

            x.bits = 0x7B; // 0 11110 11
            return x.value;
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::DenormMin>()
        {
            union
            {
                uint8_t bits;
                BFloat8 value;
            } x;

            x.bits = 0x01;
            return x.value;
        }
        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::DenormMax>()
        {
            union
            {
                uint8_t bits;
                BFloat8 value;
            } x;

            x.bits = 0x03;
            return x.value;
        }

        //  NANOO
        // NOTE: f8/bf8 has special overloading with unit8_t, so using float val and downcast it to f8/bf8 here
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::Zero>()
        {
            return static_cast<Float8_fnuz>(0.0f);
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::One>()
        {
            return static_cast<Float8_fnuz>(1.0f);
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::Two>()
        {
            return static_cast<Float8_fnuz>(2.0f);
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::NegOne>()
        {
            return static_cast<Float8_fnuz>(-1.0f);
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::Max>()
        {
            // NOTE: sign=0 exp=1111, mantissa=111.. bit pattern : 0111 1111 -> 0x7F
            union
            {
                uint8_t     bits;
                Float8_fnuz value;
            } x;

            x.bits = 0x7F;
            return x.value;
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::DenormMin>()
        {
            // NOTE: sign=0 exp=0000, mantissa=001.. bit pattern : 0x01
            //return static_cast<>(0.0009765625f);
            union
            {
                uint8_t     bits;
                Float8_fnuz value;
            } x;

            x.bits = 0x01;
            return x.value;
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::DenormMax>()
        {
            // NOTE: sign=0 exp=0000, mantissa=111.. bit pattern : 0x07
            union
            {
                uint8_t     bits;
                Float8_fnuz value;
            } x;

            x.bits = 0x07;
            return x.value;
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::NaN>()
        {
            {
                union
                {
                    uint8_t     bits;
                    Float8_fnuz value;
                } x;

                x.bits = 0x80; // NaN = 1 0000 000
                return x.value;
            }
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::Inf>()
        {
            {
                union
                {
                    uint8_t     bits;
                    Float8_fnuz value;
                } x;

                x.bits = 0x80; // no inf! returning NaN for now!
                return x.value;
            }
        }

        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::Random>()
        {
            return static_cast<Float8_fnuz>((float)((getThreadLocalRandInt() % 7) - 3));
        }

        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::BadInput>()
        {
            return getValue<Float8_fnuz, InitMode::NaN>();
        }
        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::BadOutput>()
        {
            return getValue<Float8_fnuz, InitMode::Inf>();
        }

        // BFloat8_fnuzNANOO
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::Zero>()
        {
            return static_cast<BFloat8_fnuz>(0.0f);
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::One>()
        {
            return static_cast<BFloat8_fnuz>(1.0f);
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::Two>()
        {
            return static_cast<BFloat8_fnuz>(2.0f);
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::NegOne>()
        {
            return static_cast<BFloat8_fnuz>(-1.0f);
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::NaN>()
        {
            {
                union
                {
                    uint8_t      bits;
                    BFloat8_fnuz value;
                } x;

                x.bits = 0x80; // NaN
                return x.value;
            }
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::Inf>()
        {
            {
                union
                {
                    uint8_t      bits;
                    BFloat8_fnuz value;
                } x;

                x.bits = 0x80; // no inf, returning nan
                return x.value;
            }
        }

        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::Random>()
        {
            return static_cast<BFloat8_fnuz>((float)((getThreadLocalRandInt() % 7) - 3));
        }

        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::BadInput>()
        {
            return getValue<BFloat8_fnuz, InitMode::NaN>();
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::BadOutput>()
        {
            return getValue<BFloat8_fnuz, InitMode::Inf>();
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::Max>()
        {
            union
            {
                uint8_t      bits;
                BFloat8_fnuz value;
            } x;

            x.bits = 0x7F; // 0 11111 11 -> 0111 1111 -> 0x7B
            return x.value;
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::DenormMin>()
        {
            union
            {
                uint8_t      bits;
                BFloat8_fnuz value;
            } x;

            x.bits = 0x01;
            return x.value;
        }
        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::DenormMax>()
        {
            union
            {
                uint8_t      bits;
                BFloat8_fnuz value;
            } x;

            x.bits = 0x03;
            return x.value;
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::Zero>()
        {
            return 0;
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::One>()
        {
            return 1;
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::Two>()
        {
            return 2;
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::NegOne>()
        {
            return -1;
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::Max>()
        {
            return 127;
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::DenormMin>()
        {
            throw std::runtime_error("DenormMin not available for int8_t.");
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::DenormMax>()
        {
            throw std::runtime_error("DenormMax not available for int8_t.");
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::NaN>()
        {
            throw std::runtime_error("NaN not available for int8_t.");
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for int8_t.");
        }

        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::Random>()
        {
            return static_cast<int8_t>((getThreadLocalRandInt() % 7) - 3);
        }

        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::BadInput>()
        {
            return std::numeric_limits<int8_t>::max();
        }
        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::BadOutput>()
        {
            return std::numeric_limits<int8_t>::min();
        }
#ifndef _WIN32
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::Zero>()
        {
            return Float6x32(0.0f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::One>()
        {
            return Float6x32(1.0f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::Two>()
        {
            return Float6x32(2.0f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::NegOne>()
        {
            return Float6x32(-1.0f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::Max>()
        {
            return Float6x32(7.5f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::DenormMin>()
        {
            return Float6x32(0.125f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::DenormMax>()
        {
            return Float6x32(0.875f);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::NaN>()
        {
            throw std::runtime_error("NaN not available for float6.");
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for float6.");
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::Random>()
        {
            float v0  = static_cast<float>((rand() % 7) - 3);
            float v1  = static_cast<float>((rand() % 7) - 3);
            float v2  = static_cast<float>((rand() % 7) - 3);
            float v3  = static_cast<float>((rand() % 7) - 3);
            float v4  = static_cast<float>((rand() % 7) - 3);
            float v5  = static_cast<float>((rand() % 7) - 3);
            float v6  = static_cast<float>((rand() % 7) - 3);
            float v7  = static_cast<float>((rand() % 7) - 3);
            float v8  = static_cast<float>((rand() % 7) - 3);
            float v9  = static_cast<float>((rand() % 7) - 3);
            float v10 = static_cast<float>((rand() % 7) - 3);
            float v11 = static_cast<float>((rand() % 7) - 3);
            float v12 = static_cast<float>((rand() % 7) - 3);
            float v13 = static_cast<float>((rand() % 7) - 3);
            float v14 = static_cast<float>((rand() % 7) - 3);
            float v15 = static_cast<float>((rand() % 7) - 3);
            float v16 = static_cast<float>((rand() % 7) - 3);
            float v17 = static_cast<float>((rand() % 7) - 3);
            float v18 = static_cast<float>((rand() % 7) - 3);
            float v19 = static_cast<float>((rand() % 7) - 3);
            float v20 = static_cast<float>((rand() % 7) - 3);
            float v21 = static_cast<float>((rand() % 7) - 3);
            float v22 = static_cast<float>((rand() % 7) - 3);
            float v23 = static_cast<float>((rand() % 7) - 3);
            float v24 = static_cast<float>((rand() % 7) - 3);
            float v25 = static_cast<float>((rand() % 7) - 3);
            float v26 = static_cast<float>((rand() % 7) - 3);
            float v27 = static_cast<float>((rand() % 7) - 3);
            float v28 = static_cast<float>((rand() % 7) - 3);
            float v29 = static_cast<float>((rand() % 7) - 3);
            float v30 = static_cast<float>((rand() % 7) - 3);
            float v31 = static_cast<float>((rand() % 7) - 3);

            return Float6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::BadInput>()
        {
            throw std::runtime_error("BadInput not available for float4.");
        }
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::BadOutput>()
        {
            throw std::runtime_error("BadOutput not available for float4.");
        }

        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::Zero>()
        {
            return BFloat6x32(0.0f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::One>()
        {
            return BFloat6x32(1.0f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::Two>()
        {
            return BFloat6x32(2.0f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::NegOne>()
        {
            return BFloat6x32(-1.0f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::Max>()
        {
            return BFloat6x32(7.5f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::DenormMin>()
        {
            return BFloat6x32(0.125f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::DenormMax>()
        {
            return BFloat6x32(0.875f);
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::NaN>()
        {
            throw std::runtime_error("NaN not available for float6.");
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for float6.");
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::Random>()
        {
            BFloat6x32 ret;

            float v0  = static_cast<float>((rand() % 7) - 3);
            float v1  = static_cast<float>((rand() % 7) - 3);
            float v2  = static_cast<float>((rand() % 7) - 3);
            float v3  = static_cast<float>((rand() % 7) - 3);
            float v4  = static_cast<float>((rand() % 7) - 3);
            float v5  = static_cast<float>((rand() % 7) - 3);
            float v6  = static_cast<float>((rand() % 7) - 3);
            float v7  = static_cast<float>((rand() % 7) - 3);
            float v8  = static_cast<float>((rand() % 7) - 3);
            float v9  = static_cast<float>((rand() % 7) - 3);
            float v10 = static_cast<float>((rand() % 7) - 3);
            float v11 = static_cast<float>((rand() % 7) - 3);
            float v12 = static_cast<float>((rand() % 7) - 3);
            float v13 = static_cast<float>((rand() % 7) - 3);
            float v14 = static_cast<float>((rand() % 7) - 3);
            float v15 = static_cast<float>((rand() % 7) - 3);
            float v16 = static_cast<float>((rand() % 7) - 3);
            float v17 = static_cast<float>((rand() % 7) - 3);
            float v18 = static_cast<float>((rand() % 7) - 3);
            float v19 = static_cast<float>((rand() % 7) - 3);
            float v20 = static_cast<float>((rand() % 7) - 3);
            float v21 = static_cast<float>((rand() % 7) - 3);
            float v22 = static_cast<float>((rand() % 7) - 3);
            float v23 = static_cast<float>((rand() % 7) - 3);
            float v24 = static_cast<float>((rand() % 7) - 3);
            float v25 = static_cast<float>((rand() % 7) - 3);
            float v26 = static_cast<float>((rand() % 7) - 3);
            float v27 = static_cast<float>((rand() % 7) - 3);
            float v28 = static_cast<float>((rand() % 7) - 3);
            float v29 = static_cast<float>((rand() % 7) - 3);
            float v30 = static_cast<float>((rand() % 7) - 3);
            float v31 = static_cast<float>((rand() % 7) - 3);

            return BFloat6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);

        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::BadInput>()
        {
            throw std::runtime_error("BadInput not available for float4.");
        }
        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::BadOutput>()
        {
            throw std::runtime_error("BadOutput not available for float4.");
        }


        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::Zero>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0x0;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::One>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0x22;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::Two>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0x44;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::NegOne>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0xaa;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::Max>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0x77;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::DenormMin>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0x11;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::DenormMax>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            x.bits = 0x11;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::NaN>()
        {
            throw std::runtime_error("NaN not available for float4.");
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for float4.");
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::Random>()
        {
            union
            {
                uint8_t bits;
                Float4x2 value;
            } x;

            uint8_t val0 = static_cast<uint8_t>(rand() % 16);
            uint8_t val1 = static_cast<uint8_t>(rand() % 16);
            x.bits       = (val1 << 4) | val0;
            return x.value;
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::BadInput>()
        {
            throw std::runtime_error("BadInput not available for float4.");
        }
        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::BadOutput>()
        {
            throw std::runtime_error("BadOutput not available for float4.");
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::Zero>()
        {
            throw std::runtime_error("Zero not available for E8.");
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::One>()
        {
            return E8(1.0f);
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::Two>()
        {
            return E8(2.0f);
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::NegOne>()
        {
            throw std::runtime_error("-1 not available for E8.");
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::Max>()
        {
            return E8(0xfe);
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::DenormMin>()
        {
            throw std::runtime_error("DenormMin not available for E8.");
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::DenormMax>()
        {
            throw std::runtime_error("DenormMax not available for E8.");
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::NaN>()
        {
            return E8(0xff);
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for E8.");
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::Random>()
        {
            return E8(static_cast<uint8_t>((rand() % 7) - 3 + 127));
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::BadInput>()
        {
            return E8(0xff);
        }
        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::BadOutput>()
        {
            return E8(0xff);
        }

        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::Zero>()
        {
            return 0;
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::One>()
        {
            return E5M3(1.0f);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::Two>()
        {
            return E5M3(2.0f);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::NegOne>()
        {
            throw std::runtime_error("-1 not available for E5M3.");
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::Max>()
        {
            uint8_t x = 0xfe;
            return reinterpret_cast<E5M3&>(x);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::DenormMin>()
        {
            uint8_t x = 0x01;
            return reinterpret_cast<E5M3&>(x);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::DenormMax>()
        {
            uint8_t x = 0x07;
            return reinterpret_cast<E5M3&>(x);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::NaN>()
        {
            uint8_t x = 0xff;
            return reinterpret_cast<E5M3&>(x);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::Inf>()
        {
            throw std::runtime_error("Inf not available for E5M3.");
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::Random>()
        {
            return E5M3((rand() % 7) - 3);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::BadInput>()
        {
            uint8_t x = 0xff;
            return reinterpret_cast<E5M3&>(x);
        }
        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::BadOutput>()
        {
            uint8_t x = 0xff;
            return reinterpret_cast<E5M3&>(x);
        }

        template <>
        inline bool DataInitialization::isBadInput<float>(float value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<double>(double value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<std::complex<float>>(std::complex<float> value)
        {
            return std::isnan(value.real()) && std::isnan(value.imag());
        }

        template <>
        inline bool DataInitialization::isBadInput<std::complex<double>>(std::complex<double> value)
        {
            return std::isnan(value.real()) && std::isnan(value.imag());
        }

        template <>
        inline bool DataInitialization::isBadInput<int32_t>(int32_t value)
        {
            return value == DataInitialization::getValue<int32_t, InitMode::BadInput>();
        }

        template <>
        inline bool DataInitialization::isBadInput<Int8x4>(Int8x4 value)
        {
            return value == DataInitialization::getValue<Int8x4, InitMode::BadInput>();
        }

        template <>
        inline bool DataInitialization::isBadInput<Half>(Half value)
        {
            return std::isnan(static_cast<float>(value));
        }

        template <>
        inline bool DataInitialization::isBadInput<BFloat16>(BFloat16 value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<Float8>(Float8 value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<BFloat8>(BFloat8 value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<Float8_fnuz>(Float8_fnuz value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<BFloat8_fnuz>(BFloat8_fnuz value)
        {
            return std::isnan(value);
        }

        template <>
        inline bool DataInitialization::isBadInput<int8_t>(int8_t value)
        {
            return value == DataInitialization::getValue<int8_t, InitMode::BadInput>();
        }

#ifndef _WIN32
        template <>
        inline bool DataInitialization::isBadInput<Float6x32>(Float6x32 value)
        {
            return false;
        }

        template <>
        inline bool DataInitialization::isBadInput<BFloat6x32>(BFloat6x32 value)
        {
            return false;
        }

        template <>
        inline bool DataInitialization::isBadInput<Float4x2>(Float4x2 value)
        {
            return false;
        }
#endif // !_WIN32

        template <>
        inline bool DataInitialization::isBadInput<E8>(E8 value)
        {
            return value.data == 0xff;
        }

        template <>
        inline bool DataInitialization::isBadInput<E5M3>(E5M3 value)
        {
            return value.data == 0xff;
        }

        template <>
        inline bool DataInitialization::isBadOutput<float>(float value)
        {
            return std::isinf(value);
        }

        template <>
        inline bool DataInitialization::isBadOutput<double>(double value)
        {
            return std::isinf(value);
        }

        template <>
        inline bool DataInitialization::isBadOutput<std::complex<float>>(std::complex<float> value)
        {
            return std::isinf(value.real()) && std::isinf(value.imag());
        }

        template <>
        inline bool
            DataInitialization::isBadOutput<std::complex<double>>(std::complex<double> value)
        {
            return std::isinf(value.real()) && std::isinf(value.imag());
        }

        template <>
        inline bool DataInitialization::isBadOutput<int32_t>(int32_t value)
        {
            return value == DataInitialization::getValue<int32_t, InitMode::BadOutput>();
        }

        template <>
        inline bool DataInitialization::isBadOutput<Int8x4>(Int8x4 value)
        {
            return value == DataInitialization::getValue<Int8x4, InitMode::BadOutput>();
        }

        template <>
        inline bool DataInitialization::isBadOutput<Half>(Half value)
        {
            return std::isinf(static_cast<float>(value));
        }

        template <>
        inline bool DataInitialization::isBadOutput<Float8>(Float8 value)
        {
            // OCP fp8 has no Inf, so the BadOutput guard is a NaN, which std::isinf does not match and which
            // compares unequal to itself: an untouched guard is recognised by its bits.
            Float8 guard = DataInitialization::getValue<Float8, InitMode::BadOutput>();
            return std::memcmp(&value, &guard, sizeof(value)) == 0;
        }

        template <>
        inline bool DataInitialization::isBadOutput<BFloat8>(BFloat8 value)
        {
            return std::isinf(static_cast<float>(value));
        }

        template <>
        inline bool DataInitialization::isBadOutput<Float8_fnuz>(Float8_fnuz value)
        {
            // fnuz fp8 has no Inf either: its BadOutput guard is the NaN 0x80, recognised by its bits.
            Float8_fnuz guard = DataInitialization::getValue<Float8_fnuz, InitMode::BadOutput>();
            return std::memcmp(&value, &guard, sizeof(value)) == 0;
        }

        template <>
        inline bool DataInitialization::isBadOutput<BFloat8_fnuz>(BFloat8_fnuz value)
        {
            // fnuz bf8 has no Inf either: its BadOutput guard is the NaN 0x80, recognised by its bits.
            BFloat8_fnuz guard = DataInitialization::getValue<BFloat8_fnuz, InitMode::BadOutput>();
            return std::memcmp(&value, &guard, sizeof(value)) == 0;
        }

        template <>
        inline bool DataInitialization::isBadOutput<BFloat16>(BFloat16 value)
        {
            return std::isinf(static_cast<float>(value));
        }

        template <>
        inline bool DataInitialization::isBadOutput<int8_t>(int8_t value)
        {
            return value == DataInitialization::getValue<int8_t, InitMode::BadOutput>();
        }

#ifndef _WIN32
        template <>
        inline bool DataInitialization::isBadOutput<Float6x32>(Float6x32 value)
        {
            return false;
        }

        template <>
        inline bool DataInitialization::isBadOutput<BFloat6x32>(BFloat6x32 value)
        {
            return false;
        }

        template <>
        inline bool DataInitialization::isBadOutput<Float4x2>(Float4x2 value)
        {
            return false;
        }
#endif // !_WIN32

        template <>
        inline bool DataInitialization::isBadOutput<E8>(E8 value)
        {
            return value.data == 0xff;
        }

        template <>
        inline bool DataInitialization::isBadOutput<E5M3>(E5M3 value)
        {
            return value.data == 0xff;
        }

        template <>
        inline float DataInitialization::getTrigValue<float>(int idx, bool useCos, bool useAbs)
        {
            float val = useCos ? cos(idx) : sin(idx);
            if(useAbs)
                val = std::fabs(val);
            return val;
        }

        template <>
        inline double DataInitialization::getTrigValue<double>(int idx, bool useCos, bool useAbs)
        {
            double val = useCos ? cos(idx) : sin(idx);
            if(useAbs)
                val = std::fabs(val);
            return val;
        }

        template <>
        inline Half DataInitialization::getTrigValue<Half>(int idx, bool useCos, bool useAbs)
        {
            return static_cast<Half>(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline BFloat16
            DataInitialization::getTrigValue<BFloat16>(int idx, bool useCos, bool useAbs)
        {
            return static_cast<BFloat16>(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline Float8 DataInitialization::getTrigValue<Float8>(int idx, bool useCos, bool useAbs)
        {
            return static_cast<Float8>(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline BFloat8 DataInitialization::getTrigValue<BFloat8>(int idx, bool useCos, bool useAbs)
        {
            return static_cast<BFloat8>(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline Float8_fnuz
            DataInitialization::getTrigValue<Float8_fnuz>(int idx, bool useCos, bool useAbs)
        {
            return static_cast<Float8_fnuz>(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline BFloat8_fnuz
            DataInitialization::getTrigValue<BFloat8_fnuz>(int idx, bool useCos, bool useAbs)
        {
            return static_cast<BFloat8_fnuz>(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline int32_t DataInitialization::getTrigValue<int32_t>(int idx, bool useCos, bool useAbs)
        {
            throw std::runtime_error("Trig not available for int32_t.");
        }

        template <>
        inline Int8x4 DataInitialization::getTrigValue<Int8x4>(int idx, bool useCos, bool useAbs)
        {
            throw std::runtime_error("Trig not available for Int8x4.");
        }

        template <>
        inline int8_t DataInitialization::getTrigValue<int8_t>(int idx, bool useCos, bool useAbs)
        {
            throw std::runtime_error("Trig not available for Int8.");
        }

#ifndef _WIN32
        template <>
        inline Float6x32 DataInitialization::getTrigValue<Float6x32>(int idx, bool useCos, bool useAbs)
        {
            float v0  = getTrigValue<float>(idx, useCos, useAbs);
            float v1  = getTrigValue<float>(idx, useCos, useAbs);
            float v2  = getTrigValue<float>(idx, useCos, useAbs);
            float v3  = getTrigValue<float>(idx, useCos, useAbs);
            float v4  = getTrigValue<float>(idx, useCos, useAbs);
            float v5  = getTrigValue<float>(idx, useCos, useAbs);
            float v6  = getTrigValue<float>(idx, useCos, useAbs);
            float v7  = getTrigValue<float>(idx, useCos, useAbs);
            float v8  = getTrigValue<float>(idx, useCos, useAbs);
            float v9  = getTrigValue<float>(idx, useCos, useAbs);
            float v10 = getTrigValue<float>(idx, useCos, useAbs);
            float v11 = getTrigValue<float>(idx, useCos, useAbs);
            float v12 = getTrigValue<float>(idx, useCos, useAbs);
            float v13 = getTrigValue<float>(idx, useCos, useAbs);
            float v14 = getTrigValue<float>(idx, useCos, useAbs);
            float v15 = getTrigValue<float>(idx, useCos, useAbs);
            float v16 = getTrigValue<float>(idx, useCos, useAbs);
            float v17 = getTrigValue<float>(idx, useCos, useAbs);
            float v18 = getTrigValue<float>(idx, useCos, useAbs);
            float v19 = getTrigValue<float>(idx, useCos, useAbs);
            float v20 = getTrigValue<float>(idx, useCos, useAbs);
            float v21 = getTrigValue<float>(idx, useCos, useAbs);
            float v22 = getTrigValue<float>(idx, useCos, useAbs);
            float v23 = getTrigValue<float>(idx, useCos, useAbs);
            float v24 = getTrigValue<float>(idx, useCos, useAbs);
            float v25 = getTrigValue<float>(idx, useCos, useAbs);
            float v26 = getTrigValue<float>(idx, useCos, useAbs);
            float v27 = getTrigValue<float>(idx, useCos, useAbs);
            float v28 = getTrigValue<float>(idx, useCos, useAbs);
            float v29 = getTrigValue<float>(idx, useCos, useAbs);
            float v30 = getTrigValue<float>(idx, useCos, useAbs);
            float v31 = getTrigValue<float>(idx, useCos, useAbs);

            return Float6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline BFloat6x32 DataInitialization::getTrigValue<BFloat6x32>(int idx, bool useCos, bool useAbs)
        {
            float v0  = getTrigValue<float>(idx, useCos, useAbs);
            float v1  = getTrigValue<float>(idx, useCos, useAbs);
            float v2  = getTrigValue<float>(idx, useCos, useAbs);
            float v3  = getTrigValue<float>(idx, useCos, useAbs);
            float v4  = getTrigValue<float>(idx, useCos, useAbs);
            float v5  = getTrigValue<float>(idx, useCos, useAbs);
            float v6  = getTrigValue<float>(idx, useCos, useAbs);
            float v7  = getTrigValue<float>(idx, useCos, useAbs);
            float v8  = getTrigValue<float>(idx, useCos, useAbs);
            float v9  = getTrigValue<float>(idx, useCos, useAbs);
            float v10 = getTrigValue<float>(idx, useCos, useAbs);
            float v11 = getTrigValue<float>(idx, useCos, useAbs);
            float v12 = getTrigValue<float>(idx, useCos, useAbs);
            float v13 = getTrigValue<float>(idx, useCos, useAbs);
            float v14 = getTrigValue<float>(idx, useCos, useAbs);
            float v15 = getTrigValue<float>(idx, useCos, useAbs);
            float v16 = getTrigValue<float>(idx, useCos, useAbs);
            float v17 = getTrigValue<float>(idx, useCos, useAbs);
            float v18 = getTrigValue<float>(idx, useCos, useAbs);
            float v19 = getTrigValue<float>(idx, useCos, useAbs);
            float v20 = getTrigValue<float>(idx, useCos, useAbs);
            float v21 = getTrigValue<float>(idx, useCos, useAbs);
            float v22 = getTrigValue<float>(idx, useCos, useAbs);
            float v23 = getTrigValue<float>(idx, useCos, useAbs);
            float v24 = getTrigValue<float>(idx, useCos, useAbs);
            float v25 = getTrigValue<float>(idx, useCos, useAbs);
            float v26 = getTrigValue<float>(idx, useCos, useAbs);
            float v27 = getTrigValue<float>(idx, useCos, useAbs);
            float v28 = getTrigValue<float>(idx, useCos, useAbs);
            float v29 = getTrigValue<float>(idx, useCos, useAbs);
            float v30 = getTrigValue<float>(idx, useCos, useAbs);
            float v31 = getTrigValue<float>(idx, useCos, useAbs);

            return BFloat6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline Float4x2 DataInitialization::getTrigValue<Float4x2>(int idx, bool useCos, bool useAbs)
        {
            float val0 = getTrigValue<float>(idx, useCos, useAbs);
            float val1 = getTrigValue<float>(idx + 1, useCos, useAbs);
            return Float4x2(val0, val1);
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::getTrigValue<E8>(int idx, bool useCos, bool useAbs)
        {
            return E8(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline std::complex<float>
            DataInitialization::getTrigValue<std::complex<float>>(int idx, bool useCos, bool useAbs)
        {
            return std::complex<float>(getTrigValue<float>(idx, useCos, useAbs),
                                       getTrigValue<float>(idx, useCos, useAbs));
        }

        template <>
        inline std::complex<double> DataInitialization::getTrigValue<std::complex<double>>(
            int idx, bool useCos, bool useAbs)
        {
            return std::complex<double>(getTrigValue<double>(idx, useCos, useAbs),
                                        getTrigValue<double>(idx, useCos, useAbs));
        }

        template <>
        inline E5M3 DataInitialization::getTrigValue<E5M3>(int idx, bool useCos, bool useAbs)
        {
            return E5M3(getTrigValue<float>(idx, useCos, useAbs));
        }

        template <typename>
        struct FP_PARAM;

        template <>
        struct FP_PARAM<double>
        {
            using UINT_T                = uint64_t;
            static constexpr int NUMSIG = 52;
            static constexpr int NUMEXP = 11;
        };

        template <>
        struct FP_PARAM<float>
        {
            using UINT_T                = uint32_t;
            static constexpr int NUMSIG = 23;
            static constexpr int NUMEXP = 8;
        };

        template <>
        struct FP_PARAM<BFloat16>
        {
            using UINT_T                = uint16_t;
            static constexpr int NUMSIG = 7;
            static constexpr int NUMEXP = 8;
        };

        template <>
        struct FP_PARAM<Half>
        {
            using UINT_T                = uint16_t;
            static constexpr int NUMSIG = 10;
            static constexpr int NUMEXP = 5;
        };

        template <>
        struct FP_PARAM<Float8>
        {
            using UINT_T                = uint8_t;
            static constexpr int NUMSIG = 3;
            static constexpr int NUMEXP = 4;
        };

        template <>
        struct FP_PARAM<BFloat8>
        {
            using UINT_T                = uint8_t;
            static constexpr int NUMSIG = 2;
            static constexpr int NUMEXP = 5;
        };

        template <>
        struct FP_PARAM<Float8_fnuz>
        {
            using UINT_T                = uint8_t;
            static constexpr int NUMSIG = 3;
            static constexpr int NUMEXP = 4;
        };

        template <>
        struct FP_PARAM<BFloat8_fnuz>
        {
            using UINT_T                = uint8_t;
            static constexpr int NUMSIG = 2;
            static constexpr int NUMEXP = 5;
        };

        template <>
        struct FP_PARAM<E8>
        {
            using UINT_T                = uint8_t;
            static constexpr int NUMSIG = 0;
            static constexpr int NUMEXP = 8;
        };

        template <>
        struct FP_PARAM<E5M3>
        {
            using UINT_T                = uint8_t;
            static constexpr int NUMSIG = 3;
            static constexpr int NUMEXP = 5;
        };

        template <typename T>
        struct rocm_random_common : FP_PARAM<T>
        {
            using typename FP_PARAM<T>::UINT_T;
            using FP_PARAM<T>::NUMSIG;
            using FP_PARAM<T>::NUMEXP;
            using random_fp_int_dist = std::uniform_int_distribution<UINT_T>;

            static_assert(sizeof(UINT_T) == sizeof(T), "Type sizes do not match");
            static constexpr UINT_T expmask = (((UINT_T)1 << NUMEXP) - 1) << NUMSIG;
            static constexpr UINT_T expbias = ((UINT_T)1 << (NUMEXP - 1)) - 1;
            inline static T         signsig_exp(UINT_T signsig, UINT_T exp)
            {
                union
                {
                    UINT_T u;
                    T      fp;
                };
                u = signsig & ~expmask | ((exp + expbias) << NUMSIG) & expmask;
                return fp;
            }
        };

        template <>
        inline BFloat16
            rocm_random_common<BFloat16>::signsig_exp(FP_PARAM<BFloat16>::UINT_T signsig,
                                                      FP_PARAM<BFloat16>::UINT_T exp)
        {
            // Store u as the raw bits; static_cast<BFloat16>(u) would convert it as a number.
            BFloat16 r;
            r.data = signsig & ~expmask | ((exp + expbias) << NUMSIG) & expmask;
            return r;
        }

        template <typename T, int LOW_EXP, int HIGH_EXP>
        struct rocm_random : rocm_random_common<T>
        {
            using typename rocm_random_common<T>::random_fp_int_dist;
            __attribute__((flatten)) T operator()()
            {
                static std::mt19937 rng;
                int                 exp = std::uniform_int_distribution<int>{}(rng);
                exp                     = exp % (HIGH_EXP - LOW_EXP + 1) + LOW_EXP;
                return this->signsig_exp(random_fp_int_dist{}(rng), exp);
            }
        };

        template <typename T>
        struct rocm_random_narrow_range;

        template <>
        struct rocm_random_narrow_range<double> : rocm_random<double, -189, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<float> : rocm_random<float, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<BFloat16> : rocm_random<BFloat16, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<Half> : rocm_random<Half, -100, 0>
        {
        };

        // TODO: need to check for fp8 and bf8
        template <>
        struct rocm_random_narrow_range<Float8> : rocm_random<Float8, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<BFloat8> : rocm_random<BFloat8, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<Float8_fnuz> : rocm_random<Float8_fnuz, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<BFloat8_fnuz> : rocm_random<BFloat8_fnuz, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<E8> : rocm_random<E8, -100, 0>
        {
        };

        template <>
        struct rocm_random_narrow_range<E5M3> : rocm_random<E5M3, -100, 0>
        {
        };

        template <>
        inline float DataInitialization::getValue<float, InitMode::RandomNarrow>()
        {
            return rocm_random_narrow_range<float>{}();
        }

        template <>
        inline double DataInitialization::getValue<double, InitMode::RandomNarrow>()
        {
            return rocm_random_narrow_range<double>{}();
        }

        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::RandomNarrow>()
        {
            return rocm_random_narrow_range<BFloat16>{}();
        }

        template <>
        inline Half DataInitialization::getValue<Half, InitMode::RandomNarrow>()
        {
            return rocm_random_narrow_range<Half>{}();
        }

        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::RandomNarrow>()
        {
#if defined(_WIN32)
            //msvc's STL implementation follows [rand.req.genl](1.5), so Float8 as template arg
            //is not allowed
            return Float8(rocm_random_narrow_range<float>{}());
#else
            return rocm_random_narrow_range<Float8>{}();
#endif
        }

        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::RandomNarrow>()
        {
#if defined(_WIN32)
            //msvc's STL implementation follows [rand.req.genl](1.5), so BFloat8 as template arg
            //is not allowed
            return BFloat8(rocm_random_narrow_range<float>{}());
#else
            return rocm_random_narrow_range<BFloat8>{}();
#endif
        }

        template <>
        inline Float8_fnuz DataInitialization::getValue<Float8_fnuz, InitMode::RandomNarrow>()
        {
            return rocm_random_narrow_range<Float8_fnuz>{}();
        }

        template <>
        inline BFloat8_fnuz DataInitialization::getValue<BFloat8_fnuz, InitMode::RandomNarrow>()
        {
            return rocm_random_narrow_range<BFloat8_fnuz>{}();
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::RandomNarrow>()
        {
            return std::complex<float>(rocm_random_narrow_range<float>{}(),
                                       rocm_random_narrow_range<float>{}());
        }

        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::RandomNarrow>()
        {
            return std::complex<double>(rocm_random_narrow_range<double>{}(),
                                        rocm_random_narrow_range<double>{}());
        }

        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::RandomNarrow>()
        {
            return getValue<int32_t, InitMode::Random>();
        }

        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::RandomNarrow>()
        {
            return getValue<Int8x4, InitMode::Random>();
        }

        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::RandomNarrow>()
        {
            return getValue<int8_t, InitMode::Random>();
        }

#ifndef _WIN32
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::RandomNarrow>()
        {
            float v0  = rocm_random_narrow_range<float>{}();
            float v1  = rocm_random_narrow_range<float>{}();
            float v2  = rocm_random_narrow_range<float>{}();
            float v3  = rocm_random_narrow_range<float>{}();
            float v4  = rocm_random_narrow_range<float>{}();
            float v5  = rocm_random_narrow_range<float>{}();
            float v6  = rocm_random_narrow_range<float>{}();
            float v7  = rocm_random_narrow_range<float>{}();
            float v8  = rocm_random_narrow_range<float>{}();
            float v9  = rocm_random_narrow_range<float>{}();
            float v10 = rocm_random_narrow_range<float>{}();
            float v11 = rocm_random_narrow_range<float>{}();
            float v12 = rocm_random_narrow_range<float>{}();
            float v13 = rocm_random_narrow_range<float>{}();
            float v14 = rocm_random_narrow_range<float>{}();
            float v15 = rocm_random_narrow_range<float>{}();
            float v16 = rocm_random_narrow_range<float>{}();
            float v17 = rocm_random_narrow_range<float>{}();
            float v18 = rocm_random_narrow_range<float>{}();
            float v19 = rocm_random_narrow_range<float>{}();
            float v20 = rocm_random_narrow_range<float>{}();
            float v21 = rocm_random_narrow_range<float>{}();
            float v22 = rocm_random_narrow_range<float>{}();
            float v23 = rocm_random_narrow_range<float>{}();
            float v24 = rocm_random_narrow_range<float>{}();
            float v25 = rocm_random_narrow_range<float>{}();
            float v26 = rocm_random_narrow_range<float>{}();
            float v27 = rocm_random_narrow_range<float>{}();
            float v28 = rocm_random_narrow_range<float>{}();
            float v29 = rocm_random_narrow_range<float>{}();
            float v30 = rocm_random_narrow_range<float>{}();
            float v31 = rocm_random_narrow_range<float>{}();

            return Float6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::RandomNarrow>()
        {
            float v0  = rocm_random_narrow_range<float>{}();
            float v1  = rocm_random_narrow_range<float>{}();
            float v2  = rocm_random_narrow_range<float>{}();
            float v3  = rocm_random_narrow_range<float>{}();
            float v4  = rocm_random_narrow_range<float>{}();
            float v5  = rocm_random_narrow_range<float>{}();
            float v6  = rocm_random_narrow_range<float>{}();
            float v7  = rocm_random_narrow_range<float>{}();
            float v8  = rocm_random_narrow_range<float>{}();
            float v9  = rocm_random_narrow_range<float>{}();
            float v10 = rocm_random_narrow_range<float>{}();
            float v11 = rocm_random_narrow_range<float>{}();
            float v12 = rocm_random_narrow_range<float>{}();
            float v13 = rocm_random_narrow_range<float>{}();
            float v14 = rocm_random_narrow_range<float>{}();
            float v15 = rocm_random_narrow_range<float>{}();
            float v16 = rocm_random_narrow_range<float>{}();
            float v17 = rocm_random_narrow_range<float>{}();
            float v18 = rocm_random_narrow_range<float>{}();
            float v19 = rocm_random_narrow_range<float>{}();
            float v20 = rocm_random_narrow_range<float>{}();
            float v21 = rocm_random_narrow_range<float>{}();
            float v22 = rocm_random_narrow_range<float>{}();
            float v23 = rocm_random_narrow_range<float>{}();
            float v24 = rocm_random_narrow_range<float>{}();
            float v25 = rocm_random_narrow_range<float>{}();
            float v26 = rocm_random_narrow_range<float>{}();
            float v27 = rocm_random_narrow_range<float>{}();
            float v28 = rocm_random_narrow_range<float>{}();
            float v29 = rocm_random_narrow_range<float>{}();
            float v30 = rocm_random_narrow_range<float>{}();
            float v31 = rocm_random_narrow_range<float>{}();

            return BFloat6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::RandomNarrow>()
        {
            return getValue<Float4x2, InitMode::Random>();
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::RandomNarrow>()
        {
            return getValue<E8, InitMode::Random>();
        }

        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::RandomNarrow>()
        {
            return getValue<E5M3, InitMode::Random>();
        }

        template <typename T>
        inline T getValueWithUpperLowerBoundFP(double upper = 1.0, double lower = -1.0)
        {
            return static_cast<T>(lower
                                  + static_cast<double>(getThreadLocalRandInt())
                                        / static_cast<double>(RAND_MAX / (upper - lower)));
        }

        template <typename T>
        inline T getValueWithUpperLowerBoundInteger(int upper = 128, int lower = -128)
        {
            return static_cast<T>(lower + getThreadLocalRandInt() % (upper - lower + 1));
        }

        template <>
        inline float DataInitialization::getValue<float, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundFP<float>();
        }

        template <>
        inline double DataInitialization::getValue<double, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundFP<double>();
        }

        template <>
        inline BFloat16 DataInitialization::getValue<BFloat16, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundFP<BFloat16>();
        }

        template <>
        inline Float8 DataInitialization::getValue<Float8, InitMode::RandomNegPosLimited>()
        {
            //return static_cast<Float8>(getValueWithUpperLowerBoundFP<float>());
            return getValueWithUpperLowerBoundFP<Float8>();
        }

        template <>
        inline BFloat8 DataInitialization::getValue<BFloat8, InitMode::RandomNegPosLimited>()
        {
            //return static_cast<BFloat8>(getValueWithUpperLowerBoundFP<float>());
            return getValueWithUpperLowerBoundFP<BFloat8>();
        }

        template <>
        inline Float8_fnuz
            DataInitialization::getValue<Float8_fnuz, InitMode::RandomNegPosLimited>()
        {
            //return static_cast<Float8_fnuz>(getValueWithUpperLowerBoundFP<float>());
            return getValueWithUpperLowerBoundFP<Float8_fnuz>();
        }

        template <>
        inline BFloat8_fnuz
            DataInitialization::getValue<BFloat8_fnuz, InitMode::RandomNegPosLimited>()
        {
            //return static_cast<BFloat8_fnuz>(getValueWithUpperLowerBoundFP<float>());
            return getValueWithUpperLowerBoundFP<BFloat8_fnuz>();
        }

        template <>
        inline Half DataInitialization::getValue<Half, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundFP<Half>();
        }

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::RandomNegPosLimited>()
        {
            return std::complex<float>(getValueWithUpperLowerBoundFP<float>(),
                                       getValueWithUpperLowerBoundFP<float>());
        }

        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::RandomNegPosLimited>()
        {
            return std::complex<double>(getValueWithUpperLowerBoundFP<double>(),
                                        getValueWithUpperLowerBoundFP<double>());
        }

        template <>
        inline int32_t DataInitialization::getValue<int32_t, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundInteger<int32_t>();
        }

        template <>
        inline Int8x4 DataInitialization::getValue<Int8x4, InitMode::RandomNegPosLimited>()
        {
            return Int8x4{getValueWithUpperLowerBoundInteger<int8_t>(),
                          getValueWithUpperLowerBoundInteger<int8_t>(),
                          getValueWithUpperLowerBoundInteger<int8_t>(),
                          getValueWithUpperLowerBoundInteger<int8_t>()};
        }

        template <>
        inline int8_t DataInitialization::getValue<int8_t, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundInteger<int8_t>();
        }

#ifndef _WIN32
        template <>
        inline Float6x32 DataInitialization::getValue<Float6x32, InitMode::RandomNegPosLimited>()
        {
            float v0  = getValueWithUpperLowerBoundFP<float>();
            float v1  = getValueWithUpperLowerBoundFP<float>();
            float v2  = getValueWithUpperLowerBoundFP<float>();
            float v3  = getValueWithUpperLowerBoundFP<float>();
            float v4  = getValueWithUpperLowerBoundFP<float>();
            float v5  = getValueWithUpperLowerBoundFP<float>();
            float v6  = getValueWithUpperLowerBoundFP<float>();
            float v7  = getValueWithUpperLowerBoundFP<float>();
            float v8  = getValueWithUpperLowerBoundFP<float>();
            float v9  = getValueWithUpperLowerBoundFP<float>();
            float v10 = getValueWithUpperLowerBoundFP<float>();
            float v11 = getValueWithUpperLowerBoundFP<float>();
            float v12 = getValueWithUpperLowerBoundFP<float>();
            float v13 = getValueWithUpperLowerBoundFP<float>();
            float v14 = getValueWithUpperLowerBoundFP<float>();
            float v15 = getValueWithUpperLowerBoundFP<float>();
            float v16 = getValueWithUpperLowerBoundFP<float>();
            float v17 = getValueWithUpperLowerBoundFP<float>();
            float v18 = getValueWithUpperLowerBoundFP<float>();
            float v19 = getValueWithUpperLowerBoundFP<float>();
            float v20 = getValueWithUpperLowerBoundFP<float>();
            float v21 = getValueWithUpperLowerBoundFP<float>();
            float v22 = getValueWithUpperLowerBoundFP<float>();
            float v23 = getValueWithUpperLowerBoundFP<float>();
            float v24 = getValueWithUpperLowerBoundFP<float>();
            float v25 = getValueWithUpperLowerBoundFP<float>();
            float v26 = getValueWithUpperLowerBoundFP<float>();
            float v27 = getValueWithUpperLowerBoundFP<float>();
            float v28 = getValueWithUpperLowerBoundFP<float>();
            float v29 = getValueWithUpperLowerBoundFP<float>();
            float v30 = getValueWithUpperLowerBoundFP<float>();
            float v31 = getValueWithUpperLowerBoundFP<float>();

            return Float6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline BFloat6x32 DataInitialization::getValue<BFloat6x32, InitMode::RandomNegPosLimited>()
        {
            float v0  = getValueWithUpperLowerBoundFP<float>();
            float v1  = getValueWithUpperLowerBoundFP<float>();
            float v2  = getValueWithUpperLowerBoundFP<float>();
            float v3  = getValueWithUpperLowerBoundFP<float>();
            float v4  = getValueWithUpperLowerBoundFP<float>();
            float v5  = getValueWithUpperLowerBoundFP<float>();
            float v6  = getValueWithUpperLowerBoundFP<float>();
            float v7  = getValueWithUpperLowerBoundFP<float>();
            float v8  = getValueWithUpperLowerBoundFP<float>();
            float v9  = getValueWithUpperLowerBoundFP<float>();
            float v10 = getValueWithUpperLowerBoundFP<float>();
            float v11 = getValueWithUpperLowerBoundFP<float>();
            float v12 = getValueWithUpperLowerBoundFP<float>();
            float v13 = getValueWithUpperLowerBoundFP<float>();
            float v14 = getValueWithUpperLowerBoundFP<float>();
            float v15 = getValueWithUpperLowerBoundFP<float>();
            float v16 = getValueWithUpperLowerBoundFP<float>();
            float v17 = getValueWithUpperLowerBoundFP<float>();
            float v18 = getValueWithUpperLowerBoundFP<float>();
            float v19 = getValueWithUpperLowerBoundFP<float>();
            float v20 = getValueWithUpperLowerBoundFP<float>();
            float v21 = getValueWithUpperLowerBoundFP<float>();
            float v22 = getValueWithUpperLowerBoundFP<float>();
            float v23 = getValueWithUpperLowerBoundFP<float>();
            float v24 = getValueWithUpperLowerBoundFP<float>();
            float v25 = getValueWithUpperLowerBoundFP<float>();
            float v26 = getValueWithUpperLowerBoundFP<float>();
            float v27 = getValueWithUpperLowerBoundFP<float>();
            float v28 = getValueWithUpperLowerBoundFP<float>();
            float v29 = getValueWithUpperLowerBoundFP<float>();
            float v30 = getValueWithUpperLowerBoundFP<float>();
            float v31 = getValueWithUpperLowerBoundFP<float>();

            return BFloat6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }


        template <>
        inline Float4x2 DataInitialization::getValue<Float4x2, InitMode::RandomNegPosLimited>()
        {
            return Float4x2(getValueWithUpperLowerBoundFP<float>(),
                            getValueWithUpperLowerBoundFP<float>());
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundInteger<E8>();
        }

        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::RandomNegPosLimited>()
        {
            return getValueWithUpperLowerBoundInteger<E5M3>();
        }

        // ---- UniformLowPrecision: only supported for low-precision types (FP4, FP6, BF6) ----

#define TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(T)                                        \
        template <>                                                                         \
        inline T DataInitialization::getValue<T, InitMode::UniformLowPrecision>()            \
        {                                                                                   \
            throw std::runtime_error(                                                       \
                "UniformLowPrecision init mode is only supported for low-precision "         \
                "data types (FP4, FP6, BF6).");                                             \
        }

        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(float)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(double)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(BFloat16)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(Half)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(Float8)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(BFloat8)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(Float8_fnuz)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(BFloat8_fnuz)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(int32_t)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(Int8x4)
        TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED(int8_t)

        template <>
        inline std::complex<float>
            DataInitialization::getValue<std::complex<float>, InitMode::UniformLowPrecision>()
        {
            throw std::runtime_error(
                "UniformLowPrecision init mode is only supported for low-precision "
                "data types (FP4, FP6, BF6).");
        }

        template <>
        inline std::complex<double>
            DataInitialization::getValue<std::complex<double>, InitMode::UniformLowPrecision>()
        {
            throw std::runtime_error(
                "UniformLowPrecision init mode is only supported for low-precision "
                "data types (FP4, FP6, BF6).");
        }

#undef TENSILE_UNIFORM_LOW_PRECISION_UNSUPPORTED

#ifndef _WIN32
        template <>
        inline Float6x32
            DataInitialization::getValue<Float6x32, InitMode::UniformLowPrecision>()
        {
            float maxVal = getValue<Float6x32, InitMode::Max>().getElement(0);
            float v[32];
            for(int i = 0; i < 32; i++)
                v[i] = getValueWithUpperLowerBoundFP<float>(maxVal, -maxVal);
            return Float6x32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                            v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
                            v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23],
                            v[24], v[25], v[26], v[27], v[28], v[29], v[30], v[31]);
        }

        template <>
        inline BFloat6x32
            DataInitialization::getValue<BFloat6x32, InitMode::UniformLowPrecision>()
        {
            float maxVal = getValue<BFloat6x32, InitMode::Max>().getElement(0);
            float v[32];
            for(int i = 0; i < 32; i++)
                v[i] = getValueWithUpperLowerBoundFP<float>(maxVal, -maxVal);
            return BFloat6x32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                            v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
                            v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23],
                            v[24], v[25], v[26], v[27], v[28], v[29], v[30], v[31]);
        }

        template <>
        inline Float4x2
            DataInitialization::getValue<Float4x2, InitMode::UniformLowPrecision>()
        {
            float maxVal = getValue<Float4x2, InitMode::Max>().getElement(0);
            return Float4x2(getValueWithUpperLowerBoundFP<float>(maxVal, -maxVal),
                            getValueWithUpperLowerBoundFP<float>(maxVal, -maxVal));
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::getValue<E8, InitMode::UniformLowPrecision>()
        {
            throw std::runtime_error(
                "UniformLowPrecision init mode is only supported for low-precision "
                "data types (FP4, FP6, BF6).");
        }

        template <>
        inline E5M3 DataInitialization::getValue<E5M3, InitMode::UniformLowPrecision>()
        {
            throw std::runtime_error(
                "UniformLowPrecision init mode is only supported for low-precision "
                "data types (FP4, FP6, BF6).");
        }

        template <>
        inline float DataInitialization::ConvertTo<float>(size_t i)
        {
            return static_cast<float>(i);
        }

        template <>
        inline double DataInitialization::ConvertTo<double>(size_t i)
        {
            return static_cast<double>(i);
        }

        template <>
        inline BFloat16 DataInitialization::ConvertTo<BFloat16>(size_t i)
        {
            return static_cast<BFloat16>(i);
        }

        template <>
        inline Float8 DataInitialization::ConvertTo<Float8>(size_t i)
        {
            return static_cast<Float8>(i);
        }

        template <>
        inline BFloat8 DataInitialization::ConvertTo<BFloat8>(size_t i)
        {
            return static_cast<BFloat8>(i);
        }

        template <>
        inline Float8_fnuz DataInitialization::ConvertTo<Float8_fnuz>(size_t i)
        {
            return static_cast<Float8_fnuz>(i);
        }

        template <>
        inline BFloat8_fnuz DataInitialization::ConvertTo<BFloat8_fnuz>(size_t i)
        {
            return static_cast<BFloat8_fnuz>(i);
        }

        template <>
        inline Half DataInitialization::ConvertTo<Half>(size_t i)
        {
            return static_cast<Half>(i);
        }

        template <>
        inline std::complex<float> DataInitialization::ConvertTo<std::complex<float>>(size_t i)
        {
            return std::complex<float>(static_cast<float>(i), static_cast<float>(i));
        }

        template <>
        inline std::complex<double> DataInitialization::ConvertTo<std::complex<double>>(size_t i)
        {
            return std::complex<double>(static_cast<double>(i), static_cast<double>(i));
        }

        template <>
        inline int32_t DataInitialization::ConvertTo<int32_t>(size_t i)
        {
            return static_cast<int32_t>(i);
        }

        template <>
        inline Int8x4 DataInitialization::ConvertTo<Int8x4>(size_t i)
        {
            return Int8x4{static_cast<int8_t>(i),
                          static_cast<int8_t>(i),
                          static_cast<int8_t>(i),
                          static_cast<int8_t>(i)};
        }

        template <>
        inline int8_t DataInitialization::ConvertTo<int8_t>(size_t i)
        {
            return static_cast<int8_t>(i);
        }

#ifndef _WIN32
        template <>
        inline Float6x32 DataInitialization::ConvertTo<Float6x32>(size_t i)
        {
            float v0  = float(i);
            float v1  = float(i);
            float v2  = float(i);
            float v3  = float(i);
            float v4  = float(i);
            float v5  = float(i);
            float v6  = float(i);
            float v7  = float(i);
            float v8  = float(i);
            float v9  = float(i);
            float v10 = float(i);
            float v11 = float(i);
            float v12 = float(i);
            float v13 = float(i);
            float v14 = float(i);
            float v15 = float(i);
            float v16 = float(i);
            float v17 = float(i);
            float v18 = float(i);
            float v19 = float(i);
            float v20 = float(i);
            float v21 = float(i);
            float v22 = float(i);
            float v23 = float(i);
            float v24 = float(i);
            float v25 = float(i);
            float v26 = float(i);
            float v27 = float(i);
            float v28 = float(i);
            float v29 = float(i);
            float v30 = float(i);
            float v31 = float(i);

            return Float6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline BFloat6x32 DataInitialization::ConvertTo<BFloat6x32>(size_t i)
        {
            float v0  = float(i);
            float v1  = float(i);
            float v2  = float(i);
            float v3  = float(i);
            float v4  = float(i);
            float v5  = float(i);
            float v6  = float(i);
            float v7  = float(i);
            float v8  = float(i);
            float v9  = float(i);
            float v10 = float(i);
            float v11 = float(i);
            float v12 = float(i);
            float v13 = float(i);
            float v14 = float(i);
            float v15 = float(i);
            float v16 = float(i);
            float v17 = float(i);
            float v18 = float(i);
            float v19 = float(i);
            float v20 = float(i);
            float v21 = float(i);
            float v22 = float(i);
            float v23 = float(i);
            float v24 = float(i);
            float v25 = float(i);
            float v26 = float(i);
            float v27 = float(i);
            float v28 = float(i);
            float v29 = float(i);
            float v30 = float(i);
            float v31 = float(i);

            return BFloat6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline Float4x2 DataInitialization::ConvertTo<Float4x2>(size_t i)
        {
            return Float4x2(float(i), float(i));
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::ConvertTo<E8>(size_t i)
        {
            return static_cast<E8>(static_cast<float>(i));
        }

        template <>
        inline E5M3 DataInitialization::ConvertTo<E5M3>(size_t i)
        {
            return static_cast<E5M3>(static_cast<float>(i));
        }

        template <>
        inline float DataInitialization::convertDoubleTo<float>(double value)
        {
            return static_cast<float>(value);
        }

        template <>
        inline double DataInitialization::convertDoubleTo<double>(double value)
        {
            return value;
        }

        template <>
        inline BFloat16 DataInitialization::convertDoubleTo<BFloat16>(double value)
        {
            return static_cast<BFloat16>(value);
        }

        template <>
        inline Half DataInitialization::convertDoubleTo<Half>(double value)
        {
            return static_cast<Half>(value);
        }

        template <>
        inline std::complex<float>
            DataInitialization::convertDoubleTo<std::complex<float>>(double value)
        {
            throw std::runtime_error("convertDoubleTo not available for std::complex<float>.");
        }

        template <>
        inline std::complex<double>
            DataInitialization::convertDoubleTo<std::complex<double>>(double value)
        {
            throw std::runtime_error("convertDoubleTo not available for std::complex<double>.");
        }

        template <>
        inline int32_t DataInitialization::convertDoubleTo<int32_t>(double value)
        {
            return static_cast<int32_t>(value);
        }

        template <>
        inline Int8x4 DataInitialization::convertDoubleTo<Int8x4>(double value)
        {
            throw std::runtime_error("convertDoubleTo not available for Int8x4.");
        }

        template <>
        inline int8_t DataInitialization::convertDoubleTo<int8_t>(double value)
        {
            return static_cast<int8_t>(value);
        }

        template <>
        inline Float8 DataInitialization::convertDoubleTo<Float8>(double value)
        {
            return static_cast<Float8>(value);
        }

        template <>
        inline BFloat8 DataInitialization::convertDoubleTo<BFloat8>(double value)
        {
            return static_cast<BFloat8>(value);
        }

        template <>
        inline Float8_fnuz DataInitialization::convertDoubleTo<Float8_fnuz>(double value)
        {
            return static_cast<Float8_fnuz>(value);
        }

        template <>
        inline BFloat8_fnuz DataInitialization::convertDoubleTo<BFloat8_fnuz>(double value)
        {
            return static_cast<BFloat8_fnuz>(value);
        }
#ifndef _WIN32
        template <>
        inline Float6x32 DataInitialization::convertDoubleTo<Float6x32>(double value)
        {
            float v0  = float(value);
            float v1  = float(value);
            float v2  = float(value);
            float v3  = float(value);
            float v4  = float(value);
            float v5  = float(value);
            float v6  = float(value);
            float v7  = float(value);
            float v8  = float(value);
            float v9  = float(value);
            float v10 = float(value);
            float v11 = float(value);
            float v12 = float(value);
            float v13 = float(value);
            float v14 = float(value);
            float v15 = float(value);
            float v16 = float(value);
            float v17 = float(value);
            float v18 = float(value);
            float v19 = float(value);
            float v20 = float(value);
            float v21 = float(value);
            float v22 = float(value);
            float v23 = float(value);
            float v24 = float(value);
            float v25 = float(value);
            float v26 = float(value);
            float v27 = float(value);
            float v28 = float(value);
            float v29 = float(value);
            float v30 = float(value);
            float v31 = float(value);

            return Float6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline BFloat6x32 DataInitialization::convertDoubleTo<BFloat6x32>(double value)
        {
            float v0  = float(value);
            float v1  = float(value);
            float v2  = float(value);
            float v3  = float(value);
            float v4  = float(value);
            float v5  = float(value);
            float v6  = float(value);
            float v7  = float(value);
            float v8  = float(value);
            float v9  = float(value);
            float v10 = float(value);
            float v11 = float(value);
            float v12 = float(value);
            float v13 = float(value);
            float v14 = float(value);
            float v15 = float(value);
            float v16 = float(value);
            float v17 = float(value);
            float v18 = float(value);
            float v19 = float(value);
            float v20 = float(value);
            float v21 = float(value);
            float v22 = float(value);
            float v23 = float(value);
            float v24 = float(value);
            float v25 = float(value);
            float v26 = float(value);
            float v27 = float(value);
            float v28 = float(value);
            float v29 = float(value);
            float v30 = float(value);
            float v31 = float(value);

            return BFloat6x32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            v10, v11, v12, v13, v14, v15, v16, v17, v18, v19,
                            v20, v21, v22, v23, v24, v25, v26, v27, v28, v29,
                            v30, v31);
        }

        template <>
        inline Float4x2 DataInitialization::convertDoubleTo<Float4x2>(double value)
        {
            return Float4x2(float(value), float(value));
        }
#endif // !_WIN32

        template <>
        inline E8 DataInitialization::convertDoubleTo<E8>(double value)
        {
            return static_cast<E8>(static_cast<float>(value));
        }

        template <>
        inline E5M3 DataInitialization::convertDoubleTo<E5M3>(double value)
        {
            return static_cast<E5M3>(static_cast<float>(value));
        }

        // Construct each component using its own low-precision initializer so
        // Max and denorm modes keep the fp16/bf16 range and representation.
        template <typename T, InitMode Mode>
        inline T DataInitialization::getValue()
        {
            static_assert(std::is_same_v<T, ComplexHalf>
                              || std::is_same_v<T, ComplexBFloat16>,
                          "No initializer for this tensor type.");
            using Component = typename T::ComponentType;
            if constexpr(Mode == InitMode::UniformLowPrecision)
            {
                throw std::runtime_error("UniformLowPrecision is not defined for complex tensor types.");
            }
            else if constexpr(Mode == InitMode::Zero || Mode == InitMode::One
                              || Mode == InitMode::Two || Mode == InitMode::NegOne)
            {
                return T(static_cast<float>(getValue<Component, Mode>()), 0.0f);
            }
            else
            {
                return T(static_cast<float>(getValue<Component, Mode>()),
                         static_cast<float>(getValue<Component, Mode>()));
            }
        }

        template <>
        inline ComplexHalf DataInitialization::ConvertTo<ComplexHalf>(size_t i)
        {
            return ComplexHalf(static_cast<float>(i), static_cast<float>(i));
        }

        template <>
        inline ComplexBFloat16 DataInitialization::ConvertTo<ComplexBFloat16>(size_t i)
        {
            return ComplexBFloat16(static_cast<float>(i), static_cast<float>(i));
        }

        template <>
        inline ComplexHalf DataInitialization::getTrigValue<ComplexHalf>(int idx, bool useCos, bool useAbs)
        {
            return ComplexHalf(getTrigValue<std::complex<float>>(idx, useCos, useAbs));
        }

        template <>
        inline ComplexBFloat16 DataInitialization::getTrigValue<ComplexBFloat16>(int idx, bool useCos, bool useAbs)
        {
            return ComplexBFloat16(getTrigValue<std::complex<float>>(idx, useCos, useAbs));
        }

        template <>
        inline ComplexHalf DataInitialization::convertDoubleTo<ComplexHalf>(double value)
        {
            return ComplexHalf(static_cast<float>(value), 0.0f);
        }

        template <>
        inline ComplexBFloat16 DataInitialization::convertDoubleTo<ComplexBFloat16>(double value)
        {
            return ComplexBFloat16(static_cast<float>(value), 0.0f);
        }

        template <>
        inline bool DataInitialization::isBadInput<ComplexHalf>(ComplexHalf value)
        {
            return std::isnan(static_cast<float>(value.real))
                && std::isnan(static_cast<float>(value.imag));
        }

        template <>
        inline bool DataInitialization::isBadInput<ComplexBFloat16>(ComplexBFloat16 value)
        {
            return std::isnan(static_cast<float>(value.real))
                && std::isnan(static_cast<float>(value.imag));
        }

        template <>
        inline bool DataInitialization::isBadOutput<ComplexHalf>(ComplexHalf value)
        {
            return std::isinf(static_cast<float>(value.real))
                && std::isinf(static_cast<float>(value.imag));
        }

        template <>
        inline bool DataInitialization::isBadOutput<ComplexBFloat16>(ComplexBFloat16 value)
        {
            return std::isinf(static_cast<float>(value.real))
                && std::isinf(static_cast<float>(value.imag));
        }
    } // namespace Client
} // namespace TensileLite
