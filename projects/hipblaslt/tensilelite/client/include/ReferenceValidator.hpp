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

#include "DeviceContext.hpp"
#include "RunListener.hpp"

#include "ProgramOptions.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>

#include "DataInitialization.hpp"

#include <cstddef>
#include <cstdint>
#include <roc/hostnumerics/freivalds.hpp>
#include <roc/hostnumerics/operation_types.hpp>
#include <span>
#include <vector>

namespace TensileLite
{
    namespace Client
    {

        class ClientProblemFactory;

        // GemmRS: for every rank d, reduced[d] is golden[d] (rank d's reference D) with d's token
        // segment replaced by bf16(partials[d] + sum over s != d of float(golden[s])), where
        // partials[d] is rank d's D before rounding, packed M x N.
        void gemmRSReducedReferences(ContractionProblemGemm const&           problem,
                                     std::vector<void const*> const&         golden,
                                     std::vector<std::vector<float>> const&  partials,
                                     std::vector<std::vector<uint8_t>>&      reduced);

        // Elements of rank's token segment where D (packed, ldd == M) differs from reduced.
        size_t gemmRSOwnSegmentMismatches(ContractionProblemGemm const& problem,
                                          size_t                        rank,
                                          size_t                        world,
                                          std::vector<uint8_t> const&   reduced,
                                          void const*                   d,
                                          bool                          gpu);

        class ReferenceValidator : public RunListener
        {
        public:
            ReferenceValidator(po::variables_map const& args);

            virtual bool needMoreBenchmarkRuns() const override;
            virtual void preBenchmarkRun() override;
            virtual void postBenchmarkRun() override;

            virtual void preProblem(ContractionProblem* const problem) override;
            virtual void postProblem() override;

            virtual void preSolution(ContractionSolution* const solution) override;
            virtual void postSolution() override;

            virtual bool needMoreRunsInSolution() const override;

            virtual size_t numWarmupRuns() override;
            virtual void   setNumWarmupRuns(size_t count) override;
            virtual void   preWarmup() override;
            virtual void   postWarmup(TimingEvents const& startEvents,
                                      TimingEvents const& stopEvents) override;
            virtual void   validateWarmups(std::vector<size_t> const& slots,
                                           TimingEvents const&        startEvents,
                                           TimingEvents const&        stopEvents) override;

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
                                          TimingEvents const&        stopEvents) override;

            // Returns true when any output tensor mismatches the reference.
            bool validate(ContractionProblemGemm const&        problem,
                          ContractionInputs const&             reference,
                          ContractionInputs const&             result,
                          const roc::hostnumerics::IndexRange& outputSelection,
                          BoundsCheckMode                      boundsCheck);

            bool checkResults(TensorDescriptor const&              tensor,
                              void const*                          refPtr,
                              void const*                          resPtr,
                              size_t                               maxElements,
                              bool                                 isgpu,
                              const roc::hostnumerics::IndexRange& outputSelection,
                              double                               threshold,
                              BoundsCheckMode                      boundsCheck);

            void printTensors(ContractionProblemGemm const& problem,
                              ContractionInputs const&      reference,
                              ContractionInputs const&      result);

            virtual void finalizeReport() override;

            virtual int error() const override;

            std::shared_ptr<ProblemInputs> referenceInputs(size_t card) const
            {
                return m_referenceInputs.at(card);
            }

            void setSplit(ClientProblemFactory const* split)
            {
                m_split = split;
            }

        protected:
            // Allow lifecycle tests to observe validation without device transfers.
            virtual void validateSlots(std::vector<size_t> const& slots);

        private:
            void prepareFreivalds(size_t card);
            bool validateFreivalds(size_t card, const ProblemInputs& inputs);
            using FreivaldsBatch
                = std::pair<roc::hostnumerics::FreivaldsPlan, roc::hostnumerics::Layout>;
            std::vector<std::vector<std::vector<FreivaldsBatch>>> m_freivaldsPlans;
            bool                                                  m_freivalds = false;

            void allocateResultBuffer(size_t bytes);

            // The problem device `card` runs: its slice under --split-devices, else m_problem.
            ContractionProblem* deviceProblem(size_t card) const;

            // Computes device `card`'s reference outputs, or prepares its Freivalds plans.
            void solveReference(size_t card);

            // --split-devices: point every non-owner device's reference A or B (the shared
            // operand) at the owner's host data, the data the kernels read.
            void redirectSharedInputs();

            bool shouldSkipNullTensor(const std::string& tensorName,
                                      bool               hasNullPointer,
                                      bool               hasZeroElements) const;

            std::vector<std::shared_ptr<ProblemInputs>> m_referenceInputs;
            // Indexed by device, then by GEMM within the device's problem.
            std::vector<std::vector<roc::hostnumerics::IndexRange>> m_outputSelections;
            std::vector<std::vector<uint8_t>>           m_referenceRecvs;
            std::vector<std::vector<uint8_t>>           m_gemmRSReduced;
            std::vector<std::vector<uint8_t>>           m_a2aGemmB;

            // Per device: DataInitialization::inputEpoch() the reference result was last computed with.
            // The reference is recomputed only when the epoch has moved.
            std::vector<DataInitialization::InputEpoch> m_referenceInputEpoch;

            // Debug/CI self-check: when the epoch says the inputs are unchanged, recompute the
            // reference anyway and require a bitwise-identical result. Catches a missed epoch
            // bump (stale reference) instead of letting it pass silently.
            bool   m_verifyReferenceReuse    = false;
            size_t m_verifiedReferenceReuses = 0;

            void verifyReferenceReuse(size_t device);

            size_t                   m_cpuResultBufferSize = 0;
            std::shared_ptr<uint8_t> m_cpuResultBuffer;

            ContractionProblem* m_problem = nullptr;

            ClientProblemFactory const* m_split = nullptr;

            // The unsplit operand is shared: every device validates against the owner's data.
            bool m_sharedA = false;
            bool m_sharedB = false;

            bool m_enabled;
            FusedA2A m_fusedA2A              = FusedA2A::Disabled;
            bool     m_validateAfterEnqueues = false;
            /// A, B and alpha are initialized to integers whose GemmRS FP32 sums are exact.
            bool     m_gemmRSExact           = false;

            int  m_elementsToValidate;
            bool m_printValids;
            int  m_printMax;

            bool m_printTensorA;
            bool m_printTensorB;
            bool m_printTensorC;
            bool m_printTensorD;
            bool m_printTensorRef;
            bool m_printTensorBias;
            bool m_printTensorGate;
            bool m_printTensorScaleAlphaVec;
            bool m_printTensorAmaxD;
            bool m_printAny;

            int m_numBenchmarkRuns = 0;

            bool   m_validatedSolution = false;
            bool   m_errorInSolution   = false;
            bool   m_error             = false;
            bool   m_executedSolution  = false;
            size_t m_errorsReported    = 0;

            // Returns true when any validated output on this card mismatches the reference.
            bool validateSolution(size_t card, std::shared_ptr<ProblemInputs> inputs);
            void referenceRecvs(ContractionProblemGemm const& problem);
            void gemmRSReferences(ContractionProblemGemm const& problem);
            std::vector<void const*> goldenDs() const;
            void interleaveA2AGemmReferences(ContractionProblemGemm const& problem);
        };
    } // namespace Client
} // namespace TensileLite
