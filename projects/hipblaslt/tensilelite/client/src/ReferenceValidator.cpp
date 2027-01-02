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

#include "ReferenceValidator.hpp"
#include "ClientProblemFactory.hpp"
#include "ResultComparison.hpp"
#include "ResultReporter.hpp"
#include "TimingInstrumentation.hpp"

#include "Reference.hpp"

#include <Tensile/DataTypes.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace TensileLite
{
    namespace Client
    {
        namespace
        {
            // Routes the SolveCPU timers to the per-solution categories for its lifetime.
            struct PerSolutionRefScope
            {
                explicit PerSolutionRefScope(PerSolutionRefKind kind)
                {
                    g_perSolutionRefKind = kind;
                }
                ~PerSolutionRefScope()
                {
                    g_perSolutionRefKind = PerSolutionRefKind::None;
                }
            };
        }

        ReferenceValidator::ReferenceValidator(po::variables_map const& args)
        {
            m_elementsToValidate = args["num-elements-to-validate"].as<int>();
            m_printValids        = args["print-valids"].as<bool>();
            m_printMax           = args["print-max"].as<int>();
            m_verifyReferenceReuse
                = args.count("verify-reference-reuse") && args["verify-reference-reuse"].as<bool>();
            // Also settable from the environment so the pytest-driven client runs can enable it.
            if(char const* env = std::getenv("TENSILELITE_VERIFY_REFERENCE_REUSE"))
                m_verifyReferenceReuse = m_verifyReferenceReuse || std::string(env) == "1";

            // --split-devices: the operand the split does not cut may be shared (see
            // splitPlacementError), and then every device's kernel reads the owner's copy.
            if(args.count("split-devices") && args["split-devices"].as<int>() > 1
               && args.count("split-placement") && args.count("split-dim"))
            {
                auto const placement = args["split-placement"].as<std::string>();
                auto const splitN    = args["split-dim"].as<std::string>() == "N";
                if(placement.size() == 4)
                {
                    m_sharedA = splitN && placement[0] == 'S';
                    m_sharedB = !splitN && placement[1] == 'S';
                }
            }

            m_roundingBiasCheck = args.count("rounding-bias-check")
                                  && args["rounding-bias-check"].as<bool>();
            if(args.count("rounding-bias-threshold"))
                m_roundingBiasThreshold = args["rounding-bias-threshold"].as<double>();
            if(!(m_roundingBiasThreshold > 0))
                throw std::invalid_argument("rounding-bias-threshold must be positive");

            m_printTensorA             = args["print-tensor-a"].as<bool>();
            m_printTensorB             = args["print-tensor-b"].as<bool>();
            m_printTensorC             = args["print-tensor-c"].as<bool>();
            m_printTensorD             = args["print-tensor-d"].as<bool>();
            m_printTensorRef           = args["print-tensor-ref"].as<bool>();
            m_printTensorBias          = args["print-tensor-bias"].as<bool>();
            m_printTensorGate          = args["print-tensor-gate"].as<bool>();
            m_printTensorScaleAlphaVec = args["print-tensor-scale-alpha-vec"].as<bool>();
            m_printTensorAmaxD         = args["print-tensor-amaxd"].as<bool>();

            m_printAny = m_printTensorA || m_printTensorB || m_printTensorC || m_printTensorD
                         || m_printTensorRef || m_printTensorBias || m_printTensorGate
                         || m_printTensorAmaxD;

            auto const initIs = [&args](char const* name, InitMode mode) {
                return args.count(name) && args[name].as<InitMode>() == mode;
            };
            m_gemmRSExact
                = initIs("init-a", InitMode::Random) && initIs("init-b", InitMode::Random)
                  && (initIs("init-alpha", InitMode::One) || initIs("init-alpha", InitMode::Two));

            m_enabled = m_elementsToValidate != 0 || m_printAny;
            m_validateAfterEnqueues = args.count("validate-after-enqueues")
                                      && args["validate-after-enqueues"].as<bool>();
            if(m_validateAfterEnqueues && args.count("c-equal-d") && args["c-equal-d"].as<bool>())
                throw std::runtime_error("validate-after-enqueues requires c-equal-d=false: "
                                         "repeated launches must preserve the reference inputs.");
        }

        bool ReferenceValidator::needMoreBenchmarkRuns() const
        {
            if(m_enabled && m_numBenchmarkRuns == 0)
                return true;

            return false;
        }

        void ReferenceValidator::preBenchmarkRun() {}

        void ReferenceValidator::postBenchmarkRun()
        {
            m_numBenchmarkRuns++;
        }

        void ReferenceValidator::preProblem(ContractionProblem* const problem)
        {
            if(m_enabled)
            {
                m_problem = problem;

                // Report problem context for timing correlation
                if(auto gemm = dynamic_cast<ContractionProblemGemm*>(problem))
                {
                    size_t M          = gemm->freeSizeA(0);
                    size_t N          = gemm->freeSizeB(0);
                    size_t K          = gemm->boundSize(0);
                    size_t batchCount = gemm->batchSize(0);
                    reportProblemContext(M, N, K, batchCount,
                                         TensileLite::ToString(gemm->a().dataType()),
                                         TensileLite::ToString(gemm->d().dataType()));
                }
                else if(auto grouped = dynamic_cast<ContractionProblemGroupedGemm*>(problem))
                {
                    size_t totalGemms = grouped->gemms.size();
                    for(size_t i = 0; i < totalGemms; i++)
                    {
                        auto&  g          = grouped->gemms[i];
                        size_t M          = g.freeSizeA(0);
                        size_t N          = g.freeSizeB(0);
                        size_t K          = g.boundSize(0);
                        size_t batchCount = g.batchSize(0);
                        reportGroupedProblemContext(i, totalGemms, M, N, K, batchCount,
                                                    TensileLite::ToString(g.a().dataType()),
                                                    TensileLite::ToString(g.d().dataType()));
                    }
                }

                {
                    ScopedTimer timer("cpu_data_init");
                    m_referenceInputs.clear();
                    for(size_t d = 0; d < m_devices->size(); d++)
                    {
                        ScopedDevice device((*m_devices)[d]->deviceId);
                        m_referenceInputs.push_back(
                            (*m_devices)[d]->dataInit->prepareCPUInputs(deviceProblem(d)));
                    }
                    redirectSharedInputs();
                }

                // Fused modes materialize reference copies across ranks here. If their host
                // inputs can change per solution, rebuild interleaved B before solving and
                // receive references afterward; a per-device SolveCPU alone is insufficient.
                if(auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(problem);
                   gemm != nullptr && gemm->fusedA2A() == FusedA2A::A2AGemm)
                    interleaveA2AGemmReferences(*gemm);

                {
                    ScopedTimer timer("cpu_reference_gemm");
                    for(size_t d = 0; d < m_referenceInputs.size(); d++)
                        SolveCPU(deviceProblem(d), m_referenceInputs[d].get(), m_elementsToValidate);
                }

                if(auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(problem);
                   gemm != nullptr
                   && (gemm->fusedA2A() == FusedA2A::GemmA2A
                       || gemm->fusedA2A() == FusedA2A::GemmRS))
                    referenceRecvs(*gemm);
                if(auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(problem);
                   gemm != nullptr && gemm->fusedA2A() == FusedA2A::GemmRS)
                {
                    ScopedTimer timer("cpu_reference_gemm_rs");
                    gemmRSReferences(*gemm);
                }

                // The references now match the inputs as of these epochs.
                m_referenceInputEpoch.clear();
                for(auto const& ctx : *m_devices)
                    m_referenceInputEpoch.push_back(ctx->dataInit->inputEpoch());
            }
        }

        void ReferenceValidator::redirectSharedInputs()
        {
            if((!m_sharedA && !m_sharedB) || m_referenceInputs.size() < 2)
                return;
            // The owner is the last device, as in main.cpp (attachFullOutput). The pointers refer
            // to the owner's DataInitialization host buffers, which outlive the reference inputs,
            // and the reference only reads A and B, so nothing is copied or freed here. The same
            // pointers serve the per-solution recomputation in preSolution.
            auto const& owner = dynamic_cast<ContractionInputs const&>(*m_referenceInputs.back());
            for(size_t d = 0; d + 1 < m_referenceInputs.size(); d++)
            {
                auto& inputs = dynamic_cast<ContractionInputs&>(*m_referenceInputs[d]);
                if(m_sharedA)
                {
                    inputs.a      = owner.a;
                    inputs.batchA = owner.batchA;
                    inputs.scaleA = owner.scaleA;
                    inputs.mxsa   = owner.mxsa;
                }
                if(m_sharedB)
                {
                    inputs.b      = owner.b;
                    inputs.batchB = owner.batchB;
                    inputs.scaleB = owner.scaleB;
                    inputs.mxsb   = owner.mxsb;
                }
            }
        }

        ContractionProblem* ReferenceValidator::deviceProblem(size_t card) const
        {
            return m_split ? m_split->sliceProblem(m_problem, card) : m_problem;
        }

        void ReferenceValidator::preSolution(ContractionSolution* const solution)
        {
            m_validatedSolution = false;
            m_errorInSolution   = false;
            m_executedSolution  = false;
            m_roundingBias = RoundingBiasStats();
            m_fusedA2A = solution != nullptr ? solution->problemType.fusedA2A : FusedA2A::Disabled;

            // Re-run CPU reference after DataInitialization refreshes MX inputs.
            if(!m_enabled || m_problem == nullptr || m_referenceInputs.empty()
               || solution == nullptr)
                return;

            if(auto* gemm = dynamic_cast<ContractionProblemGemm*>(m_problem))
            {
                // DataInitialization::preSolution() has already refreshed the inputs for this
                // solution (it is registered before this listener; inputEpoch() throws if not).
                // The reference only needs recomputing if that actually rewrote them. The epoch
                // is the single source of truth for that; do not re-derive it from arch/format.
                for(size_t d = 0; d < m_devices->size(); d++)
                {
                    auto const epoch = (*m_devices)[d]->dataInit->inputEpoch(solution);
                    if(epoch == m_referenceInputEpoch[d])
                    {
                        if(m_verifyReferenceReuse)
                            verifyReferenceReuse(d);
                        else
                        {
                            // Inputs unchanged: the existing reference is still correct
                            // (count-only marker).
                            ScopedTimer timer("pre_solution_ref_skipped");
                        }
                        continue;
                    }
                    m_referenceInputEpoch[d] = epoch;

                    ScopedTimer         timer("cpu_reference_gemm_per_solution_inputs_changed");
                    PerSolutionRefScope perSolutionScope(PerSolutionRefKind::InputsChanged);
                    SolveCPU(deviceProblem(d), m_referenceInputs[d].get(), m_elementsToValidate);
                }
            }
        }

        void ReferenceValidator::verifyReferenceReuse(size_t device)
        {
            auto* ref = dynamic_cast<ContractionInputs*>(m_referenceInputs[device].get());
            if(ref == nullptr || ref->d == nullptr)
                return;

            auto const& problem
                = dynamic_cast<ContractionProblemGemm const&>(*deviceProblem(device));
            size_t const         bytes = problem.d().totalAllocatedBytes();
            std::vector<uint8_t> reused(bytes);
            std::memcpy(reused.data(), ref->d, bytes);

            {
                ScopedTimer         timer("cpu_reference_gemm_per_solution_inputs_unchanged");
                PerSolutionRefScope perSolutionScope(PerSolutionRefKind::InputsUnchanged);
                SolveCPU(
                    deviceProblem(device), m_referenceInputs[device].get(), m_elementsToValidate);
            }

            if(std::memcmp(reused.data(), ref->d, bytes) != 0)
                throw std::runtime_error(
                    "Stale CPU reference: DataInitialization reported unchanged inputs "
                    "(input epoch not advanced) but recomputing the reference gave a "
                    "different result. A writer of the host inputs is missing an epoch bump.");
            ++m_verifiedReferenceReuses;
        }

        bool ReferenceValidator::needMoreRunsInSolution() const
        {
            if(m_enabled && !m_validatedSolution)
                return true;

            return false;
        }

        size_t ReferenceValidator::numWarmupRuns()
        {
            if(m_enabled && !m_validatedSolution)
                return 1;

            return 0;
        }

        void ReferenceValidator::setNumWarmupRuns(size_t count) {}

        void ReferenceValidator::preWarmup() {}

        void ReferenceValidator::postWarmup(TimingEvents const& startEvents,
                                            TimingEvents const& stopEvents)
        {
            m_executedSolution = true;
        }

        bool ReferenceValidator::validateSolution(size_t                         card,
                                                  std::shared_ptr<ProblemInputs> inputs)
        {
            if(!m_enabled)
                return false;

            bool rv = false;

            if(m_elementsToValidate != 0)
            {
                if(auto problems = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
                {
                    auto reference
                        = dynamic_cast<ContractionGroupedInputs const&>(*m_referenceInputs[card]);
                    auto result = dynamic_cast<ContractionGroupedInputs const&>(*inputs);
                    for(size_t j = 0; j < problems->gemms.size(); j++)
                    {
                        rv |= validate(problems->gemms[j], reference.grouped[j], result.grouped[j]);
                    }
                }
                else if(auto problem = dynamic_cast<ContractionProblemGemm*>(deviceProblem(card)))
                {
                    // These copy the whole ContractionInputs structs (including their vectors).
                    std::optional<ContractionInputs> reference;
                    std::optional<ContractionInputs> result;
                    {
                        ScopedTimer timer("validate_inputs_copy");
                        reference.emplace(dynamic_cast<ContractionInputs const&>(*m_referenceInputs[card]));
                        result.emplace(dynamic_cast<ContractionInputs const&>(*inputs));
                    }
                    bool const gemmRS = problem->fusedA2A() == FusedA2A::GemmRS;
                    if(gemmRS)
                        reference->d = m_gemmRSReduced.at(card).data();
                    rv = validate(*problem, *reference, *result);
                    if(gemmRS && m_gemmRSExact)
                    {
                        size_t const mismatches = gemmRSOwnSegmentMismatches(*problem,
                                                                             card,
                                                                             m_devices->size(),
                                                                             m_gemmRSReduced.at(card),
                                                                             result->d,
                                                                             result->gpu);
                        std::cout << "GemmRS rank " << card
                                  << ": own-segment elements not equal to the reference: " << mismatches
                                  << std::endl;
                        if(mismatches != 0)
                        {
                            rv                = false;
                            m_errorInSolution = true;
                            m_error           = true;
                        }
                    }

                    // OutputPeerD: this card's D also holds the slice of every other card.
                    if(m_split != nullptr && problem->outputPeerD())
                    {
                        auto const* full   = dynamic_cast<ContractionProblemGemm const*>(m_problem);
                        if(full == nullptr)
                            throw std::runtime_error("OutputPeerD needs a plain GEMM problem.");
                        const auto  bytes  = static_cast<int64_t>(full->d().elementBytes());
                        const auto  mine   = static_cast<int64_t>(m_split->sliceOffsetInD(m_problem, card));
                        for(size_t other = 0; other < m_devices->size(); other++)
                        {
                            if(other == card)
                                continue;
                            ContractionInputs peer = *result;
                            const auto theirs = static_cast<int64_t>(m_split->sliceOffsetInD(m_problem, other));
                            peer.d = static_cast<char*>(result->d) + (theirs - mine) * bytes;
                            ContractionInputs otherReference = dynamic_cast<ContractionInputs const&>(*m_referenceInputs[other]);
                            auto* otherProblem
                                = dynamic_cast<ContractionProblemGemm*>(deviceProblem(other));
                            if(otherProblem == nullptr)
                                throw std::runtime_error("OutputPeerD needs a plain GEMM problem.");
                            rv |= validate(*otherProblem, otherReference, peer);
                        }
                    }
                }
                else
                {
                    throw std::runtime_error("Failed to cast to any ContractionProblem.");
                }
            }

            return rv;
        }

        void ReferenceValidator::validateWarmups(std::vector<size_t> const& slots,
                                                 TimingEvents const&        startEvents,
                                                 TimingEvents const&        stopEvents)
        {
            if(m_enabled && !m_validatedSolution)
            {
                validateSlots(slots);
                m_validatedSolution = true;
            }
        }

        void ReferenceValidator::validateEnqueues(std::vector<size_t> const& slots,
                                                  TimingEvents const&        startEvents,
                                                  TimingEvents const&        stopEvents)
        {
            // Fused A2A validates here; others only when validate-after-enqueues is on.
            if(m_enabled && (m_validateAfterEnqueues || m_devices->size() > 1))
            {
                validateSlots(slots);
                m_validatedSolution = true;
                m_executedSolution  = true;
            }
        }

        void ReferenceValidator::validateSlots(std::vector<size_t> const& slots)
        {
            // OutputPeerD: a card's D is also written by the other cards' kernels, so every card
            // must be done before any card's D is read. Reading one card's results only waits for
            // that card.
            if(m_split != nullptr)
            {
                auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(m_problem);
                if(gemm != nullptr && gemm->outputPeerD())
                    for(size_t d = 0; d < m_devices->size(); d++)
                    {
                        ScopedDevice device((*m_devices)[d]->deviceId);
                        HIP_CHECK_EXC(hipDeviceSynchronize());
                    }
            }

            // Rounding-bias stats describe one pass: merged over devices, grouped gemms and
            // peer slices, which each hold a different part of D, but taken from the first
            // slot only, since every slot repeats the same D and would count it again.
            m_roundingBias = RoundingBiasStats();

            for(size_t d = 0; d < m_devices->size(); d++)
            {
                ScopedDevice device((*m_devices)[d]->deviceId);
                for(size_t i = 0; i < slots.size(); i++)
                {
                    auto const& inputs = (*m_devices)[d]->inputArr[slots[i]];
                    m_roundingBiasCollect = i == 0;
                    validateSolution(d, inputs);
                    m_roundingBiasCollect = false;
                    if(m_fusedA2A != FusedA2A::Disabled && m_elementsToValidate != 0)
                    {
                        auto const& problem
                            = dynamic_cast<ContractionProblemGemm const&>(*m_problem);
                        void const* ref = m_fusedA2A == FusedA2A::GemmA2A
                                                  || m_fusedA2A == FusedA2A::GemmRS
                                              ? m_referenceRecvs[d].data()
                                          : problem.a2aStagingKeep() ? m_a2aGemmB[d].data()
                                                                     : nullptr;
                        if(ref != nullptr)
                        {
                            auto const&  result = dynamic_cast<ContractionInputs const&>(*inputs);
                            const size_t recv   = ContractionProblemGemm::TENSOR::A2A_BUF;
                            checkResults(problem.tensors()[recv],
                                         ref,
                                         result.a2aBuf,
                                         result.maxElements[recv],
                                         result.gpu,
                                         1,
                                         -1.0);
                        }
                    }
                }
            }
        }

        void ReferenceValidator::interleaveA2AGemmReferences(ContractionProblemGemm const& problem)
        {
            const size_t world  = m_referenceInputs.size();
            const size_t N      = problem.freeSizeB(0);
            const size_t K      = problem.boundSize(0);
            const size_t elem   = problem.b().elementBytes();
            const size_t kLocal = K / world;

            // Each rank's B: {K/W, N, W}; reference B: [N, K] with segment s from rank s.
            std::vector<uint8_t const*> srcs;
            for(auto const& ref : m_referenceInputs)
                srcs.push_back(
                    static_cast<uint8_t const*>(dynamic_cast<ContractionInputs const&>(*ref).b));
            m_a2aGemmB.assign(world, std::vector<uint8_t>(N * K * elem));
            for(size_t d = 0; d < world; d++)
            {
                for(size_t n = 0; n < N; n++)
                    for(size_t s = 0; s < world; s++)
                        std::memcpy(m_a2aGemmB[d].data() + (n * K + s * kLocal) * elem,
                                    srcs[s] + (d * N + n) * kLocal * elem,
                                    kLocal * elem);
                dynamic_cast<ContractionInputs&>(*m_referenceInputs[d]).b = m_a2aGemmB[d].data();
            }
        }

        void ReferenceValidator::referenceRecvs(ContractionProblemGemm const& problem)
        {
            const size_t W        = m_referenceInputs.size();
            const size_t N        = problem.freeSizeB(0);
            const size_t nShard   = (size_t)problem.fusedA2AExtent() / W;
            auto const&  dDesc    = problem.d();
            const size_t elem     = dDesc.elementBytes();
            const size_t dMStride = dDesc.strides()[problem.freeIndices()[0].d];
            const size_t dNStride = dDesc.strides()[problem.freeIndices()[1].d];

            if(problem.fusedA2A() == FusedA2A::GemmRS)
            {
                // Slot src of rank dst holds rank src's golden D over dst's token segment, [token,
                // feature]; slot dst stays zero.
                const size_t M = problem.freeSizeA(0);
                const size_t S = N / W;
                m_referenceRecvs.assign(W, std::vector<uint8_t>(W * S * M * elem));
                for(size_t src = 0; src < W; src++)
                {
                    auto const* goldenD = static_cast<uint8_t const*>(
                        dynamic_cast<ContractionInputs const&>(*m_referenceInputs[src]).d);
                    for(size_t dst = 0; dst < W; dst++)
                        for(size_t t = 0; dst != src && t < S; t++)
                            for(size_t f = 0; f < M; f++)
                                std::memcpy(
                                    m_referenceRecvs[dst].data() + ((src * S + t) * M + f) * elem,
                                    goldenD + (f * dMStride + (dst * S + t) * dNStride) * elem,
                                    elem);
                }
                return;
            }

            // Slot src of rank dst holds features [dst*nShard, (dst+1)*nShard) of rank src's
            // golden D, [token, feature].
            m_referenceRecvs.assign(W, std::vector<uint8_t>(W * N * nShard * elem));
            for(size_t src = 0; src < W; src++)
            {
                auto const* goldenD = static_cast<uint8_t const*>(
                    dynamic_cast<ContractionInputs const&>(*m_referenceInputs[src]).d);
                for(size_t dst = 0; dst < W; dst++)
                    for(size_t t = 0; t < N; t++)
                        for(size_t f = 0; f < nShard; f++)
                            std::memcpy(
                                m_referenceRecvs[dst].data() + ((src * N + t) * nShard + f) * elem,
                                goldenD + ((dst * nShard + f) * dMStride + t * dNStride) * elem,
                                elem);
            }
        }

        void ReferenceValidator::gemmRSReferences(ContractionProblemGemm const& problem)
        {
            auto const&  dDesc = problem.d();
            const size_t M     = problem.freeSizeA(0);
            const size_t N     = problem.freeSizeB(0);
            if(m_elementsToValidate > 0 && m_elementsToValidate < dDesc.totalLogicalElements())
                throw std::runtime_error("GemmRS validation needs every element of D (NumElementsToValidate -1).");
            std::vector<std::vector<float>> partials;
            for(size_t d = 0; d < m_referenceInputs.size(); d++)
            {
                auto unrounded = dynamic_cast<ContractionProblemGemm const&>(*deviceProblem(d));
                for(auto t : {ContractionProblemGemm::TENSOR::C, ContractionProblemGemm::TENSOR::D})
                    unrounded.resetTensor(t, rocisa::DataType::Float, {M, N, 1}, {1, M, M * N});
                partials.emplace_back(M * N);
                ContractionInputs inputs = dynamic_cast<ContractionInputs const&>(*m_referenceInputs[d]);
                inputs.c = inputs.d = partials.back().data();
                SolveCPU(&unrounded, &inputs, m_elementsToValidate);
            }
            gemmRSReducedReferences(problem, goldenDs(), partials, m_gemmRSReduced);
        }

        std::vector<void const*> ReferenceValidator::goldenDs() const
        {
            std::vector<void const*> golden;
            for(auto const& ref : m_referenceInputs)
                golden.push_back(dynamic_cast<ContractionInputs const&>(*ref).d);
            return golden;
        }

        void gemmRSReducedReferences(ContractionProblemGemm const&          problem,
                                     std::vector<void const*> const&        golden,
                                     std::vector<std::vector<float>> const& partials,
                                     std::vector<std::vector<uint8_t>>&     reduced)
        {
            auto const&  dDesc    = problem.d();
            const size_t W        = golden.size();
            const size_t M        = problem.freeSizeA(0);
            const size_t S        = problem.freeSizeB(0) / W;
            const size_t dMStride = dDesc.strides()[problem.freeIndices()[0].d];
            const size_t dNStride = dDesc.strides()[problem.freeIndices()[1].d];
            const size_t bytes    = dDesc.totalAllocatedBytes();
            reduced.assign(W, {});
            for(size_t d = 0; d < W; d++)
            {
                auto const* own = static_cast<uint8_t const*>(golden[d]);
                reduced[d].assign(own, own + bytes);
                auto* ref = reinterpret_cast<BFloat16*>(reduced[d].data());
                for(size_t t = d * S; t < (d + 1) * S; t++)
                    for(size_t f = 0; f < M; f++)
                    {
                        const size_t i   = f * dMStride + t * dNStride;
                        float        sum = partials[d][f + t * M];
                        for(size_t s = 0; s < W; s++)
                            if(s != d)
                                sum += static_cast<float>(static_cast<BFloat16 const*>(golden[s])[i]);
                        ref[i] = BFloat16(sum);
                    }
            }
        }

        size_t gemmRSOwnSegmentMismatches(ContractionProblemGemm const& problem,
                                          size_t                        rank,
                                          size_t                        world,
                                          std::vector<uint8_t> const&   reduced,
                                          void const*                   d,
                                          bool                          gpu)
        {
            const size_t M     = problem.freeSizeA(0);
            const size_t S     = problem.freeSizeB(0) / world;
            const size_t first = rank * S * M;
            std::vector<BFloat16> own(S * M);
            auto const* src = static_cast<BFloat16 const*>(d) + first;
            if(gpu)
                HIP_CHECK_EXC(hipMemcpy(own.data(), src, own.size() * sizeof(BFloat16), hipMemcpyDeviceToHost));
            else
                std::copy(src, src + own.size(), own.begin());
            auto const* ref = reinterpret_cast<BFloat16 const*>(reduced.data()) + first;
            size_t      mismatches = 0;
            for(size_t i = 0; i < own.size(); i++)
                mismatches += own[i].data != ref[i].data;
            return mismatches;
        }

        bool ReferenceValidator::checkResults(TensorDescriptor const& tensor,
                                              void const*             refPtr,
                                              void const*             resPtr,
                                              size_t                  maxElements,
                                              bool                    isgpu,
                                              size_t                  validationStride,
                                              double                  threshold,
                                              bool                    analyzeRounding)
        {
            bool rv = false;
            switch(tensor.dataType())
            {
            case rocisa::DataType::Float:
            {
                rv = checkResultsTyped(tensor,
                                       (float const*)refPtr,
                                       (float const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::Double:
            {
                rv = checkResultsTyped(tensor,
                                       (double const*)refPtr,
                                       (double const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::ComplexFloat:
            {
                rv = checkResultsTyped(tensor,
                                       (std::complex<float> const*)refPtr,
                                       (std::complex<float> const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::ComplexDouble:
            {
                rv = checkResultsTyped(tensor,
                                       (std::complex<double> const*)refPtr,
                                       (std::complex<double> const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::ComplexHalf:
                rv = checkResultsTyped(tensor, static_cast<ComplexHalf const*>(refPtr),
                                       static_cast<ComplexHalf const*>(resPtr), maxElements,
                                       isgpu, validationStride, threshold);
                break;
            case rocisa::DataType::ComplexBFloat16:
                rv = checkResultsTyped(tensor, static_cast<ComplexBFloat16 const*>(refPtr),
                                       static_cast<ComplexBFloat16 const*>(resPtr), maxElements,
                                       isgpu, validationStride, threshold);
                break;
            case rocisa::DataType::Half:
            {
                rv = checkResultsTyped(tensor,
                                       (Half const*)refPtr,
                                       (Half const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::Float8:
            {
                rv = checkResultsTyped(tensor,
                                       (Float8 const*)refPtr,
                                       (Float8 const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::BFloat8:
            {
                rv = checkResultsTyped(tensor,
                                       (BFloat8 const*)refPtr,
                                       (BFloat8 const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::Float8_fnuz:
            {
                rv = checkResultsTyped(tensor,
                                       (Float8_fnuz const*)refPtr,
                                       (Float8_fnuz const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::BFloat8_fnuz:
            {
                rv = checkResultsTyped(tensor,
                                       (BFloat8_fnuz const*)refPtr,
                                       (BFloat8_fnuz const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::Int8x4:
            {
                throw std::runtime_error("Unsupported validator data type Int8x4 for output.");
            }
            break;
            case rocisa::DataType::Int32:
            {
                rv = checkResultsTyped(tensor,
                                       (int32_t const*)refPtr,
                                       (int32_t const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::BFloat16:
            {
                rv = checkResultsTyped(tensor,
                                       (BFloat16 const*)refPtr,
                                       (BFloat16 const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            case rocisa::DataType::Int8:
            {
                rv = checkResultsTyped(tensor,
                                       (int8_t const*)refPtr,
                                       (int8_t const*)resPtr,
                                       maxElements,
                                       isgpu,
                                       validationStride,
                                       threshold,
                                       analyzeRounding);
            }
            break;
            default:
                throw std::runtime_error("Unsupported validator data type");
            }
            if(rv)
            {
                std::cout << "Check failed in output tensor: " << tensor << std::endl;
            }
            return rv;
        }

        bool ReferenceValidator::shouldSkipNullTensor(const std::string& tensorName,
                                                      bool hasNullPointer,
                                                      bool hasZeroElements) const
        {
            // Only output tensors reach this function (filtered by isOutput() check)
            // Output tensors should never have null pointers or zero elements
            return false;
        }

        bool ReferenceValidator::validate(ContractionProblemGemm const& problem,
                                          ContractionInputs const&      reference,
                                          ContractionInputs const&      result)
        {
            if(problem.tensors().empty())
                return false;

            ScopedTimer validateTotalTimer("validate_total");
            // Like checkResults: true when any output tensor mismatches.
            bool rv = false;

            if(m_printAny)
                printTensors(problem, reference, result);

            auto const validateSetupStart = TimingClock::now();
            auto k = problem.transA() ? problem.a().sizes().at(0) : problem.a().sizes().at(1);
            bool isTF32 = (problem.f32XdlMathOp() == rocisa::DataType::XFloat32);
            bool isTF32x1 = (problem.computeInputTypeA() == rocisa::DataType::BFloat16
                && problem.computeInputTypeB() == rocisa::DataType::BFloat16
                && problem.computeType() == rocisa::DataType::Float
                && problem.a().dataType() == rocisa::DataType::Float
                && problem.b().dataType() == rocisa::DataType::Float);
            double threshold = -1.0;
            if (isTF32) {
                threshold = 0.01 * sqrt(double(k));
            } else if (isTF32x1) {
                threshold = 0.3 * sqrt(double(k));
            }
            recordTimingSince("validate_setup", validateSetupStart);

            for(size_t i = 0; i < problem.tensors().size(); i++)
            {
                auto& tensor = problem.tensors()[i];
                if(!tensor.isOutput())
                    continue;

                size_t validationStride = 1;
                if(m_elementsToValidate > 0 && m_elementsToValidate < tensor.totalLogicalElements())
                    validationStride
                        = NextPrime(tensor.totalAllocatedElements() / m_elementsToValidate);

                void const* refPtr = nullptr;
                void const* resPtr = nullptr;
                switch(static_cast<ContractionProblemGemm::TENSOR>(i))
                {
                case ContractionProblemGemm::TENSOR::A:
                {
                    refPtr = reference.a;
                    resPtr = result.a;
                }
                break;
                case ContractionProblemGemm::TENSOR::B:
                {
                    refPtr = reference.b;
                    resPtr = result.b;
                }
                break;
                case ContractionProblemGemm::TENSOR::C:
                {
                    refPtr = reference.c;
                    resPtr = result.c;
                }
                break;
                case ContractionProblemGemm::TENSOR::D:
                {
                    refPtr = reference.d;
                    resPtr = result.d;
                }
                break;
                case ContractionProblemGemm::TENSOR::E:
                {
                    refPtr = reference.e;
                    resPtr = result.e;
                }
                break;
                case ContractionProblemGemm::TENSOR::BIAS:
                {
                    refPtr = reference.bias;
                    resPtr = result.bias;
                }
                break;
                case ContractionProblemGemm::TENSOR::GATE_RESIDUAL:
                {
                    refPtr = reference.gateResidual;
                    resPtr = result.gateResidual;
                }
                break;
                case ContractionProblemGemm::TENSOR::SCALEA:
                {
                    refPtr = reference.scaleA;
                    resPtr = result.scaleA;
                }
                break;
                case ContractionProblemGemm::TENSOR::SCALEB:
                {
                    refPtr = reference.scaleB;
                    resPtr = result.scaleB;
                }
                break;
                case ContractionProblemGemm::TENSOR::SCALEC:
                {
                    refPtr = reference.scaleC;
                    resPtr = result.scaleC;
                }
                break;
                case ContractionProblemGemm::TENSOR::SCALED:
                {
                    refPtr = reference.scaleD;
                    resPtr = result.scaleD;
                }
                break;
                case ContractionProblemGemm::TENSOR::SCALEALPHAVEC:
                {
                    refPtr = reference.scaleAlphaVec;
                    resPtr = result.scaleAlphaVec;
                }
                break;
                case ContractionProblemGemm::TENSOR::Synchronizer:
                {
                    refPtr = reference.Synchronizer;
                    resPtr = result.Synchronizer;
                }
                break;
                case ContractionProblemGemm::TENSOR::AMAXD:
                {
                    refPtr = reference.amaxD;
                    resPtr = result.amaxD;
                }

                break;
                default:
                    throw std::runtime_error("Unrecognized output tensor.");
                }

                TensorDescriptor const* validationTensor = &tensor;

                if(Debug::Instance().printTensorInfo())
                    std::cout << "Validating tensor " << validationTensor->getName()
                              << ", cpu pointer " << refPtr << ", gpu pointer " << resPtr
                              << ", size = " << result.maxElements[i] << std::endl;

                // Check if we should skip this tensor due to null pointers or zero elements
                bool hasNullPointer = (resPtr == nullptr || refPtr == nullptr);
                bool hasZeroElements = (result.maxElements[i] == 0);

                if(shouldSkipNullTensor(tensor.getName(), hasNullPointer, hasZeroElements))
                {
                    continue;
                }

                // If we reach here with null pointers or zero elements, it's an error
                if(hasNullPointer || hasZeroElements)
                {
                    std::stringstream ss;
                    ss << "Unexpected null pointer or zero elements for tensor " << tensor.getName()
                       << " (resPtr=" << resPtr << ", refPtr=" << refPtr
                       << ", maxElements=" << result.maxElements[i] << ")";
                    throw std::runtime_error(ss.str());
                }

                rv |= checkResults(*validationTensor,
                    refPtr,
                    resPtr,
                    result.maxElements[i],
                    result.gpu,
                    validationStride,
                    threshold,
                    i == ContractionProblemGemm::TENSOR::D);
            }
            return rv;
        }

        void ReferenceValidator::allocateResultBuffer(size_t bytes)
        {
            // Only skip reallocation if size matches AND buffer is valid
            if(m_cpuResultBufferSize == bytes && m_cpuResultBuffer.get() != nullptr)
                return;

            m_cpuResultBuffer.reset();

            uint8_t* buffer;
            HIP_CHECK_EXC(hipHostMalloc((void**)&buffer, bytes, 0));
            m_cpuResultBuffer.reset(buffer, [](uint8_t* p) { HIP_CHECK_EXC(hipHostFree(p)); });
            m_cpuResultBufferSize = bytes;
        }

        void ReferenceValidator::printTensors(ContractionProblemGemm const& problem,
                                              ContractionInputs const&      reference,
                                              ContractionInputs const&      result)
        {
            size_t requiredBufferSize = 0;

            std::cout << "reference alpha: " << ToString(reference.alpha)
                      << ", beta: " << ToString(reference.beta) << std::endl;
            std::cout << "result    alpha: " << ToString(result.alpha)
                      << ", beta: " << ToString(result.beta) << std::endl;

            if(m_printTensorA)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.a().totalAllocatedBytes());
            if(m_printTensorB)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.b().totalAllocatedBytes());
            if(m_printTensorC)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.c().totalAllocatedBytes());
            if(m_printTensorD)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.d().totalAllocatedBytes());
            if(m_printTensorRef)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.d().totalAllocatedBytes());
            if(m_printTensorBias)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.bias().totalAllocatedBytes());
            if(m_printTensorGate)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.gateResidual().totalAllocatedBytes());
            if(m_printTensorScaleAlphaVec)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.scaleAlphaVec().totalAllocatedBytes());
            if(m_printTensorAmaxD)
                requiredBufferSize
                    = std::max(requiredBufferSize, problem.amaxd().totalAllocatedBytes());

            allocateResultBuffer(requiredBufferSize);

            if(m_printTensorA)
            {
                m_reporter->logTensor(
                    LogLevel::Verbose, "A", reference.a, problem.a(), reference.a);
                if(problem.a().dataType() == rocisa::DataType::Float4
                   && problem.mxBlockA() > 0)
                {
                    m_reporter->logTensor(LogLevel::Verbose,
                                          "MXSA",
                                          reference.mxsa,
                                          problem.mxsa(),
                                          reference.mxsa);
                }
                if(problem.sparse() && problem.sparse() != 2)
                {
                    m_reporter->logTensor(LogLevel::Verbose,
                                          "Compressed A",
                                          reference.compressed,
                                          problem.compressed(),
                                          reference.compressed);
                }
            }

            if(m_printTensorB)
            {
                m_reporter->logTensor(
                    LogLevel::Verbose, "B", reference.b, problem.b(), reference.b);
                if(problem.b().dataType() == rocisa::DataType::Float4
                   && problem.mxBlockB() > 0)
                {
                    m_reporter->logTensor(LogLevel::Verbose,
                                          "MXSB",
                                          reference.mxsb,
                                          problem.mxsb(),
                                          reference.mxsb);
                }
                if(problem.sparse() && problem.sparse() == 2)
                {
                    m_reporter->logTensor(LogLevel::Verbose,
                                          "Compressed B",
                                          reference.compressed,
                                          problem.compressed(),
                                          reference.compressed);
                }
            }

            if(m_printTensorA || m_printTensorB)
            {
                if(problem.sparse())
                {
                    m_reporter->logTensor(LogLevel::Verbose,
                                          "Metadata",
                                          reference.metadata,
                                          problem.metadata(),
                                          reference.metadata);
                }
            }

            if(result.c == result.d && (m_printTensorC || m_printTensorD))
            {
                // If the pointers are the same, only print the buffer once.
                HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                        result.c,
                                        problem.c().totalAllocatedBytes(),
                                        hipMemcpyDeviceToHost));
                m_reporter->logTensor(
                    LogLevel::Verbose, "C_D", m_cpuResultBuffer.get(), problem.c(), result.c);
            }
            else
            {
                if(m_printTensorC)
                {
                    HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                            result.c,
                                            problem.c().totalAllocatedBytes(),
                                            hipMemcpyDeviceToHost));
                    m_reporter->logTensor(
                        LogLevel::Verbose, "C", m_cpuResultBuffer.get(), problem.c(), result.c);
                }

                if(m_printTensorD)
                {
                    HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                            result.d,
                                            problem.d().totalAllocatedBytes(),
                                            hipMemcpyDeviceToHost));
                    m_reporter->logTensor(
                        LogLevel::Verbose, "D", m_cpuResultBuffer.get(), problem.d(), result.d);
                }
            }

            if(m_printTensorRef)
            {
                m_reporter->logTensor(
                    LogLevel::Verbose, "Ref", reference.d, problem.d(), reference.d);
            }

            if(m_printTensorBias)
            {
                HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                        result.bias,
                                        problem.bias().totalAllocatedBytes(),
                                        hipMemcpyDeviceToHost));
                m_reporter->logTensor(LogLevel::Verbose,
                                      "bias",
                                      m_cpuResultBuffer.get(),
                                      problem.bias(),
                                      result.bias);
            }
            if(m_printTensorGate)
            {
                HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                        result.gateResidual,
                                        problem.gateResidual().totalAllocatedBytes(),
                                        hipMemcpyDeviceToHost));
                m_reporter->logTensor(LogLevel::Verbose,
                                      "gateResidual",
                                      m_cpuResultBuffer.get(),
                                      problem.gateResidual(),
                                      result.gateResidual);
            }
            if(m_printTensorScaleAlphaVec)
            {
                HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                        result.scaleAlphaVec,
                                        problem.scaleAlphaVec().totalAllocatedBytes(),
                                        hipMemcpyDeviceToHost));
                m_reporter->logTensor(LogLevel::Verbose,
                                      "scaleAlphaVec",
                                      m_cpuResultBuffer.get(),
                                      problem.scaleAlphaVec(),
                                      result.scaleAlphaVec);
            }

            if(m_printTensorAmaxD)
            {
                HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(),
                                        result.amaxD,
                                        problem.amaxd().totalAllocatedBytes(),
                                        hipMemcpyDeviceToHost));
                m_reporter->logTensor(LogLevel::Verbose,
                                      "AmaxD Ref",
                                      reference.amaxD,
                                      problem.amaxd(),
                                      reference.amaxD);
                m_reporter->logTensor(LogLevel::Verbose,
                                      "AmaxD GPU",
                                      m_cpuResultBuffer.get(),
                                      problem.amaxd(),
                                      result.amaxD);
            }
        }

        template <typename ValidType, typename Comparator>
        void forEachElement(TensorDescriptor const& tensor,
                            ValidType const*        reference,
                            ValidType const*        resultData,
                            size_t                  validationStride,
                            Comparator&             compare)
        {
            if(validationStride == 1)
            {
                std::vector<size_t> coord(tensor.dimensions());
                size_t outerCount
                    = CoordCount(tensor.sizes().begin() + 1, tensor.sizes().end());

                size_t       elemNumberBase = 0;
                const size_t innerDimSize   = tensor.sizes()[0];
                const size_t initialStride  = tensor.strides()[0];

                for(size_t i = 0; i < outerCount; i++)
                {
                    CoordNumbered(i,
                                  coord.begin() + 1,
                                  coord.end(),
                                  tensor.sizes().begin() + 1,
                                  tensor.sizes().end());
                    size_t baseElemIndex = tensor.index(coord);

                    for(size_t j = 0; j < innerDimSize; j++)
                    {
                        size_t elemIndex  = baseElemIndex + (j * initialStride);
                        size_t elemNumber = elemNumberBase + j;

                        compare(reference[elemIndex], resultData[elemIndex],
                                elemIndex, elemNumber);
                    }
                    elemNumberBase += innerDimSize;
                }
            }
            else
            {
                std::vector<size_t> coord(tensor.dimensions());
                for(size_t elemNumber = 0;
                    elemNumber < tensor.totalLogicalElements();
                    elemNumber += validationStride)
                {
                    CoordNumbered(elemNumber,
                                  coord.begin(),
                                  coord.end(),
                                  tensor.sizes().begin(),
                                  tensor.sizes().end());
                    size_t elemIndex = tensor.index(coord);

                    compare(reference[elemIndex], resultData[elemIndex],
                            elemIndex, elemNumber);
                }
            }
        }

        template <typename ValidType>
        bool ReferenceValidator::checkResultsTyped(TensorDescriptor const& tensor,
                                                   ValidType const*        reference,
                                                   ValidType const*        result,
                                                   size_t                  maxElement,
                                                   bool                    isgpu,
                                                   size_t                  validationStride,
                                                   double                  threshold,
                                                   bool                    analyzeRounding)
        {
            ScopedTimer checkTypedTimer("validate_check_results_typed");
            size_t elementsToCopy       = tensor.totalAllocatedElements();
            size_t elementsOffsetToCopy = 0;
            size_t elementsBeforeData   = 0;
            size_t elementsAfterData    = 0;

            BoundsCheckMode boundsCheck = (*m_devices)[0]->dataInit->getCurBoundsCheck();
            // For NaN bounds checking, copy the full padded buffer from GPU for all tensors
            if(boundsCheck == BoundsCheckMode::NaN)
                elementsToCopy = maxElement;
            size_t bytesToCopy = elementsToCopy * sizeof(ValidType);

            // Check if we should skip this tensor due to null pointers or no data
            bool hasNullPointer = (result == nullptr || reference == nullptr);
            bool hasZeroElements = (bytesToCopy == 0 || maxElement == 0);

            if(shouldSkipNullTensor(tensor.getName(), hasNullPointer, hasZeroElements))
            {
                return true;
            }

            // If we reach here with null pointers or no data, it's an error
            if(hasNullPointer || hasZeroElements)
            {
                std::stringstream ss;
                ss << "Unexpected null pointer or no data for tensor " << tensor.getName()
                   << " (result=" << result << ", reference=" << reference
                   << ", bytesToCopy=" << bytesToCopy << ", maxElement=" << maxElement << ")";
                throw std::runtime_error(ss.str());
            }

            {
                ScopedTimer timer("validate_result_buffer_alloc");
                allocateResultBuffer(bytesToCopy);
            }

            auto copykind = isgpu ? hipMemcpyDeviceToHost : hipMemcpyHostToHost;

            // For NaN bounds checking, the result pointer points to valid data (middle of buffer)
            // We need to adjust it back to buffer start to copy the NaN padding
            void const* copySource = result;
            if(boundsCheck == BoundsCheckMode::NaN)
            {
                // Match the EXACT allocation logic in copyBadInputBuffers:
                // dPadding = totalElements - totalAllocatedElements()  (in elements)
                // dPadding = multiplyElementSize(dPadding, elementBytes())  (convert to bytes)
                // dPadding = round to multiple of (2 * ceil(max(1, elementBytes)))  (ensure alignment)
                // dstOffset = dst + dPadding / 2  (divide bytes by 2)
                ptrdiff_t paddingElements = maxElement - tensor.totalAllocatedElements();
                size_t paddingBytes = multiplyElementSize(paddingElements, tensor.elementBytes());

                // Ensure paddingBytes/2 is properly aligned for the element type
                // Match the exact rounding logic from copyBadInputBuffers
                float elementBytes = tensor.elementBytes();
                size_t alignmentBytes = 2 * static_cast<size_t>(std::ceil(std::max(1.0f, elementBytes)));
                paddingBytes = (paddingBytes / alignmentBytes) * alignmentBytes;

                size_t bytesBeforeData = paddingBytes / 2;

                copySource = (uint8_t const*)result - bytesBeforeData;

                // Calculate elementsBeforeData for bounds checking display
                // Note: for sub-byte types this may not be exact due to rounding
                elementsBeforeData = bytesBeforeData / std::max(static_cast<size_t>(1),
                                                                 static_cast<size_t>(tensor.elementBytes()));
                elementsAfterData
                    = elementsToCopy - (tensor.totalAllocatedElements() + elementsBeforeData);
            }

            {
                ScopedTimer timer("validate_gpu_readback");
                HIP_CHECK_EXC(hipMemcpy(m_cpuResultBuffer.get(), copySource, bytesToCopy, copykind));
            }
            // If there was extra data allocated before the tensor to do bounds
            // checking, resultBuffer is the whole allocation, while resultData
            // points directly to the result.
            ValidType const* resultBuffer
                = reinterpret_cast<ValidType const*>(m_cpuResultBuffer.get());
            ValidType const* resultData      = resultBuffer + elementsBeforeData;
            ValidType const* resultAfterData = resultData + tensor.totalAllocatedElements();

            FastPointwiseComparison<ValidType> compareValid(m_printMax > 0, threshold);
            InvalidComparison<ValidType>   compareInvalid(m_printMax, m_printMax > 0);

            size_t boundsCheckElements = 0;

            {
                ScopedTimer timer("validate_element_comparison");

                for(ptrdiff_t i = 0; i < elementsBeforeData; i++)
                {
                    boundsCheckElements++;
                    compareInvalid.before(resultBuffer[i], i, elementsBeforeData);
                }

                forEachElement(tensor, reference, resultData, validationStride, compareValid);

                if(boundsCheck == BoundsCheckMode::NaN && validationStride == 1)
                {
                    std::vector<size_t> coord(tensor.dimensions());
                    size_t outerCount
                        = CoordCount(tensor.sizes().begin() + 1, tensor.sizes().end());
                    size_t       prevBaseIndex = 0;
                    const size_t innerDimSize  = tensor.sizes()[0];

                    for(size_t i = 0; i < outerCount; i++)
                    {
                        CoordNumbered(i,
                                      coord.begin() + 1,
                                      coord.end(),
                                      tensor.sizes().begin() + 1,
                                      tensor.sizes().end());
                        size_t baseElemIndex = tensor.index(coord);

                        if(baseElemIndex != 0
                           && baseElemIndex != prevBaseIndex + innerDimSize)
                        {
                            for(auto innerIndex = prevBaseIndex + innerDimSize;
                                innerIndex < baseElemIndex;
                                innerIndex++)
                            {
                                compareInvalid.inside(
                                    resultData[innerIndex], innerIndex, baseElemIndex);
                            }
                        }
                        prevBaseIndex = baseElemIndex;
                    }
                }

                for(ptrdiff_t i = 0; i < elementsAfterData; i++)
                {
                    compareInvalid.after(resultAfterData[i], i, elementsAfterData);
                }
            }

            if(boundsCheckElements > 0)
                std::cout << "Performed bounds check on " << boundsCheckElements << " elements ("
                          << elementsBeforeData << " before data)" << std::endl;

            if((compareValid.errorCount() > 0 || m_printValids) && m_printMax > 0)
            {
                ScopedTimer timer("validate_mismatch_printing");

                PointwiseComparison<ValidType> comparePrint(
                    m_printValids, m_printMax, false, threshold);

                forEachElement(tensor, reference, resultData, validationStride, comparePrint);
            }

            {
                ScopedTimer timer("validate_report");
                compareValid.report();
                compareInvalid.report();
            }

            if constexpr(SignedErrorComparison<ValidType>::supported)
            {
                if(m_roundingBiasCheck && analyzeRounding && m_roundingBiasCollect)
                {
                    ScopedTimer timer("validate_rounding_bias");

                    SignedErrorComparison<ValidType> compareSign;
                    forEachElement(tensor, reference, resultData, validationStride, compareSign);
                    m_roundingBias.merge(compareSign.stats());
                }
            }

            if(compareValid.error() || compareInvalid.error())
            {
                m_errorInSolution = true;
                m_error           = true;

                return true;
            }

            return false;
        }

        void ReferenceValidator::postSolution()
        {
            ScopedTimer timer("post_solution_validation");
            if(!m_executedSolution)
                return;

            if(m_enabled && !m_validatedSolution)
                return;

            if(m_elementsToValidate != 0)
            {
                if(m_errorInSolution)
                {
                    m_errorsReported++;
                    m_reporter->report(ResultKey::Validation, "FAILED");
                }
                else
                    m_reporter->report(ResultKey::Validation, "PASSED");
            }
            else
            {
                m_reporter->report(ResultKey::Validation, "NO_CHECK");
            }

            if(m_roundingBiasCheck)
                reportRoundingBias();

            m_errorInSolution = false;
        }

        void ReferenceValidator::reportRoundingBias()
        {
            // Information only: columns in the result row, never a validation failure.
            auto const& rb = m_roundingBias;
            m_reporter->report(ResultKey::RoundingBias, rb.verdict(m_roundingBiasThreshold));
            m_reporter->report(ResultKey::RoundingBiasZ, rb.signZ());
            m_reporter->report(ResultKey::RoundingBiasZMagnitude, rb.magnitudeZ());
            m_reporter->report(ResultKey::RoundingBiasMeanUlp, rb.meanUlp());
            m_reporter->report(ResultKey::RoundingBiasBelow, static_cast<uint64_t>(rb.below()));
            m_reporter->report(ResultKey::RoundingBiasAbove, static_cast<uint64_t>(rb.above()));

            if(m_reporter->logAtLevel(LogLevel::Debug))
                m_reporter->logMessage(LogLevel::Debug,
                                       rb.detail("d", m_roundingBiasThreshold));

            m_roundingBias = RoundingBiasStats();
        }

        void ReferenceValidator::postProblem() {}

        void ReferenceValidator::finalizeReport()
        {
            if(m_verifyReferenceReuse)
                std::cout << "REFERENCE_REUSE_VERIFIED:" << m_verifiedReferenceReuses << std::endl;
        }

        int ReferenceValidator::error() const
        {
            return m_errorsReported;
        }
    } // namespace Client
} // namespace TensileLite
