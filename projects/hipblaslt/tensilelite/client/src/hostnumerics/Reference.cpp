// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Product-private TensileLite execution policy around the descriptor adapter.

#include <TensileLite/Client/hostnumerics/GemmInvocationAdapter.hpp>
#include <TensileLite/Client/hostnumerics/HostNumericsBridge.hpp>
#include <TensileLite/Client/hostnumerics/Reference.hpp>

#include "TimingInstrumentation.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace TensileLite
{
    namespace
    {
        using Client::hostnumerics::GemmInvocationAdapter;
        using Client::hostnumerics::TranslationFailure;
        using roc::hostnumerics::GemmBackend;
        using roc::hostnumerics::IndexRange;

        [[noreturn]] void throwTranslationFailure(const TranslationFailure& failure)
        {
            throw std::runtime_error("TensileLite HostNumerics translation failed: "
                                     + failure.reason);
        }

        bool usesInterleavedComplex(ContractionProblemGemm const& problem)
        {
            for(const auto& descriptor : {problem.a(), problem.b(), problem.c(), problem.d()})
                if(Client::getInterleavedComplexComponentType(descriptor.dataType()))
                    return true;
            return false;
        }

        // A copy whose interleaved complex tensors hold std::complex<float> at the same element
        // offsets.
        class ComplexFloatProblem : public ContractionProblemGemm
        {
        public:
            explicit ComplexFloatProblem(ContractionProblemGemm const& problem)
                : ContractionProblemGemm(problem)
            {
            }

            void setTensorDataType(size_t tensor, rocisa::DataType type)
            {
                m_tensors[tensor].setDataType(type);
            }
        };

        template <typename Indices>
        void executeTranslatedGemm(ContractionProblemGemm const&         problem,
                                   ContractionInputs const&              inputs,
                                   const Indices&                        indices,
                                   const roc::hostnumerics::Permutation& order,
                                   GemmBackend                           backend);

        // ComplexHalf and ComplexBFloat16 operands are decoded exactly, multiplied as
        // ComplexFloat, and D is rounded once per component.
        template <typename Indices>
        void executeInterleavedComplexGemm(ContractionProblemGemm const&         problem,
                                           ContractionInputs const&              inputs,
                                           const Indices&                        indices,
                                           const roc::hostnumerics::Permutation& order,
                                           GemmBackend                           backend)
        {
            if(inputs.batchA || inputs.batchB || inputs.batchC || inputs.batchD || inputs.peerD)
                throw std::runtime_error("The complex FP16 and BF16 reference supports strided "
                                         "batches with one D buffer only.");
            using TENSOR = ContractionProblemGemm::TENSOR;
            ComplexFloatProblem                             decodedProblem(problem);
            ContractionInputs                               decodedInputs = inputs;
            std::array<std::vector<std::complex<float>>, 4> values;
            const auto decode = [&](TENSOR tensor, void const* data, int64_t byteOffset) {
                const auto& descriptor = problem.tensor(tensor);
                if(!Client::getInterleavedComplexComponentType(descriptor.dataType()))
                    return data;
                decodedProblem.setTensorDataType(tensor, rocisa::DataType::ComplexFloat);
                if(data == nullptr)
                    return data;
                auto& decoded = values[tensor];
                decoded.resize(descriptor.totalAllocatedElements());
                Client::decodeInterleavedComplex(descriptor.dataType(),
                                                 static_cast<std::byte const*>(data) + byteOffset,
                                                 decoded);
                return static_cast<void const*>(decoded.data());
            };
            const auto rebase = [](void const* original, void const* decoded, int64_t& offset) {
                if(decoded != original)
                    offset = 0;
                return decoded;
            };
            decodedInputs.a = rebase(inputs.a,
                                     decode(TENSOR::A, inputs.a, inputs.batchOffsetA),
                                     decodedInputs.batchOffsetA);
            decodedInputs.b = rebase(inputs.b,
                                     decode(TENSOR::B, inputs.b, inputs.batchOffsetB),
                                     decodedInputs.batchOffsetB);
            decodedInputs.c = rebase(inputs.c,
                                     decode(TENSOR::C, inputs.c, inputs.batchOffsetC),
                                     decodedInputs.batchOffsetC);
            decodedInputs.d
                = const_cast<void*>(rebase(inputs.d,
                                           decode(TENSOR::D, inputs.d, inputs.batchOffsetD),
                                           decodedInputs.batchOffsetD));
            if(Client::getInterleavedComplexComponentType(problem.computeInputTypeA()))
                decodedProblem.setComputeInputTypeA(rocisa::DataType::ComplexFloat);
            if(Client::getInterleavedComplexComponentType(problem.computeInputTypeB()))
                decodedProblem.setComputeInputTypeB(rocisa::DataType::ComplexFloat);

            executeTranslatedGemm(decodedProblem, decodedInputs, indices, order, backend);

            if(Client::getInterleavedComplexComponentType(problem.d().dataType())
               && inputs.d != nullptr)
                Client::encodeInterleavedComplex(problem.d().dataType(),
                                                 values[TENSOR::D],
                                                 static_cast<std::byte*>(inputs.d)
                                                     + inputs.batchOffsetD);
        }

        template <typename Indices>
        void executeTranslatedGemm(ContractionProblemGemm const&         problem,
                                   ContractionInputs const&              inputs,
                                   const Indices&                        indices,
                                   const roc::hostnumerics::Permutation& order,
                                   GemmBackend                           backend)
        {
            if(usesInterleavedComplex(problem))
            {
                executeInterleavedComplexGemm(problem, inputs, indices, order, backend);
                return;
            }
            auto translation
                = Client::hostnumerics::translateGemmInvocation(problem, inputs, indices, order);
            if(std::holds_alternative<TranslationFailure>(translation))
                throwTranslationFailure(std::get<TranslationFailure>(translation));
            GemmInvocationAdapter adapter = std::move(std::get<GemmInvocationAdapter>(translation));
            adapter.execute(backend);
        }
    } // namespace

    namespace Client
    {
        void executeReferenceGemm(const ContractionProblemGemm&         problem,
                                  const ContractionInputs&              inputs,
                                  const roc::hostnumerics::IndexRange&  indices,
                                  const roc::hostnumerics::Permutation& order,
                                  roc::hostnumerics::GemmBackend        backend)
        {
            executeTranslatedGemm(problem, inputs, indices, order, backend);
        }

        void executeReferenceGemm(const ContractionProblemGemm&         problem,
                                  const ContractionInputs&              inputs,
                                  const std::set<size_t>&               indices,
                                  const roc::hostnumerics::Permutation& order,
                                  roc::hostnumerics::GemmBackend        backend)
        {
            executeTranslatedGemm(problem, inputs, indices, order, backend);
        }

        void executeReferenceGemm(ContractionProblemGemm const&  problem,
                                  ContractionInputs const&       inputs,
                                  roc::hostnumerics::IndexRange  outputSelection,
                                  roc::hostnumerics::GemmBackend backend)
        {
            executeTranslatedGemm(
                problem, inputs, outputSelection, referenceIndexOrder(problem.d()), backend);
        }

        void executeReferenceGemm(ContractionProblemGemm const&  problem,
                                  ContractionInputs const&       inputs,
                                  ReferenceElements              elements,
                                  roc::hostnumerics::GemmBackend backend)
        {
            executeReferenceGemm(
                problem, inputs, referenceIndexRange(problem.d(), elements), backend);
        }

        void SolveGemmCPU(ContractionProblemGemm const& problem,
                          ContractionInputs const&      inputs,
                          roc::hostnumerics::IndexRange outputSelection)
        {
            ScopedTimer timer(solveCpuReferenceCategory());
            executeReferenceGemm(problem,
                                 inputs,
                                 std::move(outputSelection),
                                 roc::hostnumerics::GemmBackend::Automatic);
        }

        void SolveGemmCPU(ContractionProblemGemm const& problem,
                          ContractionInputs const&      inputs,
                          ReferenceElements             elements)
        {
            SolveGemmCPU(problem, inputs, referenceIndexRange(problem.d(), elements));
        }

        void SolveCPU(ContractionProblem const*                      problem,
                      ProblemInputs const*                           inputs,
                      std::span<const roc::hostnumerics::IndexRange> outputSelections)
        {
            if(auto groupedProblem = dynamic_cast<ContractionProblemGroupedGemm const*>(problem))
            {
                auto refInput = dynamic_cast<ContractionGroupedInputs const*>(inputs);
                if(!refInput)
                    throw std::runtime_error("Unable to cast input to ContractionGroupedInputs.");
                if(groupedProblem->gemms.size() != refInput->grouped.size())
                    throw std::runtime_error("Mismatched number of grouped problems and inputs.");
                if(groupedProblem->gemms.size() != outputSelections.size())
                    throw std::runtime_error(
                        "Mismatched number of grouped problems and output selections.");

                for(uint64_t i = 0; i < groupedProblem->gemms.size(); ++i)
                {
                    ContractionProblemGemm groupedGemm  = groupedProblem->gemms[i];
                    ContractionInputs      groupedInput = refInput->grouped[i];
                    SolveGemmCPU(groupedGemm, groupedInput, outputSelections[i]);
                }
                return;
            }

            if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(problem))
            {
                auto refInput = dynamic_cast<ContractionInputs const*>(inputs);
                if(!refInput)
                    throw std::runtime_error("Unable to cast input to ContractionInputs.");
                if(outputSelections.size() != 1)
                    throw std::runtime_error(
                        "An ungrouped GEMM requires exactly one output selection.");
                SolveGemmCPU(*gemmProblem, *refInput, outputSelections.front());
                return;
            }

            throw std::runtime_error("[Reference] Failed to cast to any ContractionProblem");
        }
    } // namespace Client
} // namespace TensileLite
