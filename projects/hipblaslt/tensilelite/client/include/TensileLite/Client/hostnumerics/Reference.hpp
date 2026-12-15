/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2024 Advanced Micro Devices, Inc. All rights reserved.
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

// TensileLite client-private adapter.

// TensileLite reference API owned by the shared HostNumerics component.

#include <Tensile/ContractionProblem.hpp>
#include <TensileLite/Client/hostnumerics/ReferenceElements.hpp>

#include <Tensile/DataTypes.hpp>
#include <memory>
#include <roc/hostnumerics/gemm.hpp>
#include <span>

namespace TensileLite::Client::hostnumerics
{
    // Synchronous CPU references can share the DataInitialization buffers for A, B and C.
    struct CpuGemmInputs : ContractionInputs
    {
        using ContractionInputs::ContractionInputs;

        struct Allocation
        {
            std::shared_ptr<void> data;
            size_t                bytes = 0;
            rocisa::DataType      type  = rocisa::DataType::None;
        };

        Allocation storageA;
        Allocation storageB;
        Allocation storageC;
    };
}

namespace TensileLite
{
    namespace Client
    {
        void SolveCPU(ContractionProblem const*                      contraction,
                      ProblemInputs const*                           inputs,
                      std::span<const roc::hostnumerics::IndexRange> outputSelections);

        // Specialized solver for ungrouped GEMM problems. Automatic execution
        // selects among the component-owned implementations.
        void SolveGemmCPU(ContractionProblemGemm const& problem,
                          ContractionInputs const&      inputs,
                          roc::hostnumerics::IndexRange outputSelection);

        void SolveGemmCPU(ContractionProblemGemm const& problem,
                          ContractionInputs const&      inputs,
                          ReferenceElements             elements);

        // Translates and executes one ungrouped GEMM. Unsupported descriptors or
        // backends throw std::runtime_error before copying the current batch's
        // staged outputs to caller storage.
        void executeReferenceGemm(const ContractionProblemGemm&         problem,
                                  const ContractionInputs&              inputs,
                                  const roc::hostnumerics::IndexRange&  indices,
                                  const roc::hostnumerics::Permutation& order,
                                  roc::hostnumerics::GemmBackend        backend);

        void executeReferenceGemm(const ContractionProblemGemm&         problem,
                                  const ContractionInputs&              inputs,
                                  const std::set<size_t>&               indices,
                                  const roc::hostnumerics::Permutation& order,
                                  roc::hostnumerics::GemmBackend        backend);

        template <typename Indices>
        void executeReferenceGemm(const ContractionProblemGemm& problem,
                                  const ContractionInputs&      inputs,
                                  const Indices&                indices,
                                  roc::hostnumerics::LastDimensionFastest,
                                  roc::hostnumerics::GemmBackend backend)
        {
            executeReferenceGemm(
                problem,
                inputs,
                indices,
                roc::hostnumerics::Permutation::identity(problem.d().sizes().size()),
                backend);
        }

        void executeReferenceGemm(ContractionProblemGemm const&  problem,
                                  ContractionInputs const&       inputs,
                                  roc::hostnumerics::IndexRange  outputSelection,
                                  roc::hostnumerics::GemmBackend backend);

        void executeReferenceGemm(ContractionProblemGemm const&  problem,
                                  ContractionInputs const&       inputs,
                                  ReferenceElements              elements,
                                  roc::hostnumerics::GemmBackend backend);

    } // namespace Client
} // namespace TensileLite
