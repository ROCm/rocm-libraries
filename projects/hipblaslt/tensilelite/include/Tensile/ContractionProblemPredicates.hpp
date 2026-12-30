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

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PredicateDebugger.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/ScaleAlphaVec.hpp>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <vector>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    namespace Predicates
    {
        /**
 * \addtogroup Predicates
 * @{
 */
        /**
 * @brief ContractionProblemGemm predicates
 */
        namespace Contraction
        {
            struct Free0SizeMultiple
                : public Predicate_CRTP<Free0SizeMultiple, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                Free0SizeMultiple() = default;
                Free0SizeMultiple(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "Free0SizeMultiple";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (!problem.transposeC01() ? problem.freeSizeA(index)
                                                    : problem.freeSizeB(index))
                               % value
                           == 0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    int freeSize = !problem.transposeC01() ? problem.freeSizeA(index)
                                                           : problem.freeSizeB(index);
                    return debugEvalCmp(problem, stream, "prob", freeSize, "%", "sol", value);
                }
            };

            struct Free1SizeMultiple
                : public Predicate_CRTP<Free1SizeMultiple, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                Free1SizeMultiple() = default;
                Free1SizeMultiple(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "Free1SizeMultiple";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (!problem.transposeC01() ? problem.freeSizeB(index)
                                                    : problem.freeSizeA(index))
                               % value
                           == 0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    int freeSize = !problem.transposeC01() ? problem.freeSizeB(index)
                                                           : problem.freeSizeA(index);
                    return debugEvalCmp(problem, stream, "prob", freeSize, "%", "sol", value);
                }
            };

            struct BatchSizeMultiple
                : public Predicate_CRTP<BatchSizeMultiple, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                BatchSizeMultiple() = default;
                BatchSizeMultiple(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "BatchSizeMultiple";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.batchSize(index) % value == 0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.batchSize(index), "%", "sol", value);
                }
            };

            struct BatchSizeEqual : public Predicate_CRTP<BatchSizeEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                BatchSizeEqual() = default;
                BatchSizeEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "BatchSizeEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.batchSize(index) == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.batchSize(index), "==", "sol", value);
                }
            };

            struct SynchronizerSizeCheck
                : public Predicate_CRTP<SynchronizerSizeCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t             index;
                std::array<int, 6> value;

                SynchronizerSizeCheck() = default;
                SynchronizerSizeCheck(size_t index, std::array<int, 6> value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "SynchronizerSizeCheck";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    int16_t gsu = problem.getParams().gsu() != 0 ? problem.getParams().gsu() : value[5];
                    if(gsu == -1 || gsu == 1)
                        return 1;

                    // WorkGroup numbers x number of global write instruction x Wave numbers
                    // M/MT0 x N/MT1 x NumElementsPerThread/StoreVectorWidth x x Wavenumbers x batch
                    uint32_t synchronizerUsage = (std::ceil(static_cast<float>(problem.freeSizeA(0)) / value[0])
                                * std::ceil(static_cast<float>(problem.freeSizeB(0)) / value[1]))
                                   * value[2] * value[4] * value[3] * problem.d().sizes()[2];

                    // Guards the GSU (MBSK) region. A non-grouped GEMM is handed
                    // the base of the buffer and may use every slot; a grouped
                    // GEMM is handed the slot at its problem index, so one slot
                    // bounds it and the group has to fit in the slots that exist.
                    if(!problem.groupedGemm())
                        return synchronizerUsage
                               <= GsuSynchronizerElements * SynchronizerGroupedSlots;

                    return synchronizerUsage <= GsuSynchronizerElements
                           && problem.groupedGemmCount() <= SynchronizerGroupedSlots;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    // Mirrors operator(): an unsplit GSU never reaches the
                    // flags, and printing a usage row for it would read as a
                    // failure next to a passing verdict.
                    int16_t gsu = problem.getParams().gsu() != 0 ? problem.getParams().gsu() : value[5];
                    if(gsu == -1 || gsu == 1)
                        return debugEvalCmp(problem, stream, "gsu", gsu, "in", "unsplit", "{-1,1}");

                    uint32_t synchronizerUsage
                        = (std::ceil(static_cast<float>(problem.freeSizeA(0)) / value[0])
                           * std::ceil(static_cast<float>(problem.freeSizeB(0)) / value[1]))
                          * (value[2]) * (value[4]) * value[3] * problem.d().sizes()[2];

                    // Report both halves of the grouped condition: a group wider
                    // than the slots is rejected however small its usage, so a
                    // usage row alone would read as a pass next to the verdict.
                    if(problem.groupedGemm())
                        return debugEvalCmp(problem,
                                            stream,
                                            "prob",
                                            synchronizerUsage,
                                            "<=",
                                            "limit",
                                            GsuSynchronizerElements,
                                            "gemms",
                                            problem.groupedGemmCount(),
                                            "<=",
                                            "slots",
                                            SynchronizerGroupedSlots);

                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        synchronizerUsage,
                                        "<=",
                                        "limit",
                                        GsuSynchronizerElements * SynchronizerGroupedSlots);
                }
            };

            struct BoundSizeMultiple
                : public Predicate_CRTP<BoundSizeMultiple, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                int64_t index;
                size_t  value;

                BoundSizeMultiple() = default;
                BoundSizeMultiple(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "BoundSizeMultiple";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(index < 0)
                        return problem.boundSize(problem.boundIndices().size() + index) % value
                               == 0;
                    else
                        return problem.boundSize(index) % value == 0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    int index_mod = index < 0 ? problem.boundIndices().size() + index : index;
                    return debugEvalCmp(
                        problem, stream, "prob", problem.boundSize(index_mod), "%", "sol", value);
                }
            };

            struct ProblemSizeEqual
                : public Predicate_CRTP<ProblemSizeEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                ProblemSizeEqual() = default;
                ProblemSizeEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "ProblemSizeEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.problemSizes()[index] == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.problemSizes()[index], "==", "sol", value);
                }
            };

            struct MaxProblemSizeGreaterThan
                : public Predicate_CRTP<MaxProblemSizeGreaterThan, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                size_t value;

                MaxProblemSizeGreaterThan() = default;
                MaxProblemSizeGreaterThan(size_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MaxProblemSizeGreaterThan";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.maxProblemSize() > value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.maxProblemSize(), ">", "sol", value);
                }
            };

            // If the tensor contains no free dimensions, then the first batch dimension
            // serves as the leading free size
            struct LeadingFree0SizesGreaterOrEqual
                : public Predicate_CRTP<LeadingFree0SizesGreaterOrEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                size_t value;

                LeadingFree0SizesGreaterOrEqual() = default;
                LeadingFree0SizesGreaterOrEqual(size_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "LeadingFree0SizesGreaterOrEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    assert(problem.batchIndices().size() <= 1);
                    // TODO: this is not quite right since it assumes batchSize(0) is lowest
                    // order in index assignments
                    //   If tensor contains multiple batch dims this may not be true.
                    //   Really should modify Contractions.py to select SizeN >= value, based on
                    //   desired index requirement
                    return (problem.freeIndicesA().size() ? problem.freeSizeA(0) >= value
                                                          : problem.batchSize(0) >= value);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    int size = problem.freeIndicesA().size() ? problem.freeSizeA(0)
                                                             : problem.batchSize(0);
                    return debugEvalCmp(problem, stream, "prob", size, ">=", "sol", value);
                }
            };

            struct LeadingFree1SizesGreaterOrEqual
                : public Predicate_CRTP<LeadingFree1SizesGreaterOrEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                size_t value;

                LeadingFree1SizesGreaterOrEqual() = default;
                LeadingFree1SizesGreaterOrEqual(size_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "LeadingFree1SizesGreaterOrEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    assert(problem.batchIndices().size() <= 1);
                    // TODO: this is not quite right since it assumes batchSize(0) is lowest
                    // order in index assignments
                    //   If tensor contains multiple batch dims this may not be true.
                    //   Really should modify Contractions.py to select SizeN >= value, based on
                    //   desired index requirement
                    if(problem.groupedGemm())
                        return (problem.freeIndicesB().size()
                                    ? problem.freeSizeB(0) >= value || problem.freeSizeB(0) == 0
                                    : problem.batchSize(0) >= value || problem.freeSizeB(0) == 0);
                    return (problem.freeIndicesB().size() ? problem.freeSizeB(0) >= value
                                                          : problem.batchSize(0) >= value);
                }
                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    int size = problem.freeIndicesB().size() ? problem.freeSizeB(0)
                                                             : problem.batchSize(0);
                    return debugEvalCmp(problem, stream, "prob", size, ">=", "sol", value);
                }
            };

            struct SizeEqual : public Predicate_CRTP<SizeEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                SizeEqual() = default;
                SizeEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "SizeEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.size(index) == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.size(index), "==", "sol", value);
                }
            };

            struct SizeGreaterThan : public Predicate_CRTP<SizeGreaterThan, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                SizeGreaterThan() = default;
                SizeGreaterThan(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "SizeGreaterThan";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (problem.size(index) > value);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.size(index), ">", "sol", value);
                }
            };

            struct SizeLessThan : public Predicate_CRTP<SizeLessThan, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                SizeLessThan() = default;
                SizeLessThan(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "SizeLessThan";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (problem.size(index) < value);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.size(index), "<", "sol", value);
                }
            };

            struct SizeMultiple : public Predicate_CRTP<SizeMultiple, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                SizeMultiple() = default;
                SizeMultiple(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "SizeMultiple";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return ((problem.size(index) % value) == 0);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.size(index), "%", "sol", value);
                }
            };

            struct Range
            {
                size_t min = 0;
                size_t max = std::numeric_limits<size_t>::max();
            };

            inline std::ostream& operator<<(std::ostream& stream, Range const& range)
            {
                return stream << "min: " << range.min << ", max: " << range.max;
            }

            struct SizeInRange : public Predicate_CRTP<SizeInRange, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                Range  value;

                SizeInRange() = default;
                SizeInRange(size_t index, Range value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "SizeInRange";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (problem.size(index) >= value.min) && (problem.size(index) < value.max);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob_low",
                                        problem.size(index),
                                        ">=",
                                        "sol_low",
                                        value.min,
                                        "prob_high",
                                        problem.size(index),
                                        "<",
                                        "sol_high",
                                        value.max);
                }
            };

            struct StrideAEqual : public Predicate_CRTP<StrideAEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                StrideAEqual() = default;
                StrideAEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "StrideAEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.a().strides()[index] == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.a().strides()[index], "==", "sol", value);
                }
            };

            struct StrideBEqual : public Predicate_CRTP<StrideBEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                StrideBEqual() = default;
                StrideBEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "StrideBEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.b().strides()[index] == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.b().strides()[index], "==", "sol", value);
                }
            };

            // Divisibility of one A or B stride, in elements. A zero (broadcast) stride never
            // satisfies it, because the kernels that declare it take the stride as a byte kernarg.
            template <typename Class, TensorDescriptor const& (ContractionProblemGemm::*tensor)() const>
            struct OperandStrideMultiple : public Predicate_CRTP<Class, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index = 0;
                size_t value = 0;

                OperandStrideMultiple() = default;
                OperandStrideMultiple(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    std::vector<size_t> const& strides = (problem.*tensor)().strides();
                    if(value == 0 || index >= strides.size() || strides[index] == 0)
                        return false;
                    return strides[index] % value == 0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool                       rv      = (*this)(problem);
                    std::vector<size_t> const& strides = (problem.*tensor)().strides();
                    std::ostringstream         details;
                    if(index >= strides.size())
                        details << "index=" << index << " out of range, strides=" << strides.size();
                    else
                        details << "prob=" << strides[index] << " % sol=" << value << " == 0";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct StrideAMultiple
                : public OperandStrideMultiple<StrideAMultiple, &ContractionProblemGemm::a>
            {
                using OperandStrideMultiple::OperandStrideMultiple;
                StrideAMultiple() = default;

                static std::string Type()
                {
                    return "StrideAMultiple";
                }
            };

            struct StrideBMultiple
                : public OperandStrideMultiple<StrideBMultiple, &ContractionProblemGemm::b>
            {
                using OperandStrideMultiple::OperandStrideMultiple;
                StrideBMultiple() = default;

                static std::string Type()
                {
                    return "StrideBMultiple";
                }
            };

            // Handwritten kernels that address a whole tensor through one buffer resource
            // declare the first byte extent they cannot address (the shipped skinny MXFP8
            // kernels declare 2^31). Each tensor's allocated bytes and its leading stride in
            // bytes must stay below it; the stride is passed as a 32-bit kernel argument and is
            // not part of the allocated bytes when a dimension has size 1.
            struct TensorBytesLessThan
                : public Predicate_CRTP<TensorBytesLessThan, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                size_t value = 0;

                TensorBytesLessThan() = default;
                TensorBytesLessThan(size_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "TensorBytesLessThan";
                }

                // Leading stride in bytes, 0 for a tensor with no leading dimension.
                static size_t leadingStrideBytes(TensorDescriptor const& tensor)
                {
                    if(tensor.dimensions() < 2)
                        return 0;
                    return multiplyElementSize(tensor.strides()[1], tensor.elementBytes());
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    for(TensorDescriptor const* tensor :
                        {&problem.a(), &problem.b(), &problem.c(), &problem.d()})
                    {
                        if(tensor->empty())
                            continue;
                        if(tensor->totalAllocatedBytes() >= value)
                            return false;
                        if(leadingStrideBytes(*tensor) >= value)
                            return false;
                    }
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool const         rv = (*this)(problem);
                    std::ostringstream details;
                    char               name = 'A';
                    for(TensorDescriptor const* tensor :
                        {&problem.a(), &problem.b(), &problem.c(), &problem.d()})
                    {
                        char const tensorName = name++;
                        if(tensor->empty())
                            continue;
                        details << tensorName << " alloc bytes=" << tensor->totalAllocatedBytes()
                                << " ld bytes=" << leadingStrideBytes(*tensor) << "; ";
                    }
                    details << "< sol=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // Handwritten kernels that read the padded HostPreSwizzle MX scale layout declare
            // it. A caller that hands over compactly packed scales (hipBLASLt does for every
            // format but Block_32_UE8M0_32_8_EXT) sets the custom-kernel packed flags, and the
            // kernel would read the wrong scales.
            struct MXScalesPreSwizzled
                : public Predicate_CRTP<MXScalesPreSwizzled, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                static std::string Type()
                {
                    return "MXScalesPreSwizzled";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return !problem.customKernelMXScaleAIsPacked()
                           && !problem.customKernelMXScaleBIsPacked();
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool               rv = (*this)(problem);
                    std::ostringstream details;
                    details << "packed scaleA=" << problem.customKernelMXScaleAIsPacked()
                            << " scaleB=" << problem.customKernelMXScaleBIsPacked()
                            << " sol=pre-swizzled";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct StrideCEqual : public Predicate_CRTP<StrideCEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                StrideCEqual() = default;
                StrideCEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "StrideCEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.c().strides()[index] == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.c().strides()[index], "==", "sol", value);
                }
            };

            struct StrideDEqual : public Predicate_CRTP<StrideDEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t index;
                size_t value;

                StrideDEqual() = default;
                StrideDEqual(size_t index, size_t value)
                    : index(index)
                    , value(value)
                {
                }

                static std::string Type()
                {
                    return "StrideDEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.d().strides()[index] == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.d().strides()[index], "==", "sol", value);
                }
            };

            struct LDCEqualsLDD : public Predicate_CRTP<LDCEqualsLDD, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                static std::string Type()
                {
                    return "LDCEqualsLDD";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.c().strides()[1] == problem.d().strides()[1];
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob_c_stride",
                                        problem.c().strides()[1],
                                        "==",
                                        "prob_d_stride",
                                        problem.d().strides()[1]);
                }
            };

            struct CEqualsD : public Predicate_CRTP<CEqualsD, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                static std::string Type()
                {
                    return "CEqualsD";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.cEqualsD();
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.cEqualsD(), "==", "sol", true);
                }
            };

            struct AmaxDCheck : public Predicate_CRTP<AmaxDCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                AmaxDCheck() = default;
                AmaxDCheck(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "AmaxDCheck";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    bool amaxDStatusEqual = (problem.outputAmaxD() == value);

                    // if value is true, then we also need to check gsu
                    // otherwise we just check outputAmaxD
                    if(value)
                        return amaxDStatusEqual && (problem.getParams().gsu() == 0 || problem.getParams().gsu() == 1);
                    else
                        return amaxDStatusEqual;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob_amaxD=" << problem.outputAmaxD() << " == sol_amaxD=" << value;
                    if(value)
                        details << ", prob_gsu=" << problem.getParams().gsu() << " (must be 0 or 1)";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // A problem with a peer D buffer runs only kernels that store to it, and the reverse.
            struct PeerDCheck : public Predicate_CRTP<PeerDCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                PeerDCheck() = default;
                PeerDCheck(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "PeerDCheck";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.outputPeerD() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob_peerD=" << problem.outputPeerD() << " == sol_peerD=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct BetaZero : public Predicate_CRTP<BetaZero, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                BetaZero() = default;

                static std::string Type()
                {
                    return "BetaZero";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.beta() == 0.0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem, stream, "prob", problem.beta(), "==", "sol", 0.0);
                }
            };

            struct BetaOne : public Predicate_CRTP<BetaOne, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                BetaOne() = default;

                static std::string Type()
                {
                    return "BetaOne";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.beta() == 1.0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem, stream, "prob", problem.beta(), "==", "sol", 1.0);
                }
            };

            struct HighPrecisionAccumulateEqual
                : public Predicate_CRTP<HighPrecisionAccumulateEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                HighPrecisionAccumulateEqual() = default;
                HighPrecisionAccumulateEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "HighPrecisionAccumulate";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.highPrecisionAccumulate() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.highPrecisionAccumulate(),
                                        "==",
                                        "sol",
                                        value);
                }
            };

            struct KernelLanguageCompatible
                : public Predicate_CRTP<KernelLanguageCompatible, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                KernelLanguage value;

                KernelLanguageCompatible() = default;
                KernelLanguageCompatible(KernelLanguage value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "KernelLanguageCompatible";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.kernelLanguage() == value
                           || problem.kernelLanguage() == KernelLanguage::Any;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.kernelLanguage(),
                                        "==",
                                        "sol",
                                        value,
                                        "prob",
                                        problem.kernelLanguage(),
                                        "==",
                                        "sol_any",
                                        KernelLanguage::Any);
                }
            };

            struct DeterministicModeEqual
                : public Predicate_CRTP<DeterministicModeEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                DeterministicModeEqual() = default;
                DeterministicModeEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "DeterministicMode";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.deterministicMode() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.deterministicMode(), "==", "sol", value);
                }
            };

            struct AIGreaterThanEqual
                : public Predicate_CRTP<AIGreaterThanEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };

                double value;

                AIGreaterThanEqual() = default;
                AIGreaterThanEqual(double value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "AIGreaterThanEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.arithmeticIntensity() >= value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem, stream, "prob", problem.arithmeticIntensity(), ">=", "sol", value);
                }
            };

            struct AILessThanEqual : public Predicate_CRTP<AILessThanEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };

                double value;

                AILessThanEqual() = default;
                AILessThanEqual(double value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "AILessThanEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.arithmeticIntensity() <= value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem, stream, "prob", problem.arithmeticIntensity(), "<=", "sol", value);
                }
            };

            struct AlphaValue : public Predicate_CRTP<AlphaValue, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };

                ScalarValue value;

                AlphaValue() = default;
                AlphaValue(ScalarValue value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "AlphaValue";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.alphaRestriction() == value || value == ScalarValue::Any;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.alphaRestriction(),
                                        "==",
                                        "sol",
                                        value,
                                        "sol",
                                        value,
                                        "==",
                                        "sol_any",
                                        ScalarValue::Any);
                }
            };

            struct BetaValue : public Predicate_CRTP<BetaValue, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };

                ScalarValue value;

                BetaValue() = default;
                BetaValue(ScalarValue value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "BetaValue";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.betaRestriction() == value || value == ScalarValue::Any;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.betaRestriction(),
                                        "==",
                                        "sol",
                                        value,
                                        "sol",
                                        value,
                                        "==",
                                        "sol_any",
                                        ScalarValue::Any);
                }
            };

            struct TypesEqual : public Predicate_CRTP<TypesEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                TypesEqual() = default;

                std::array<rocisa::DataType, 6> value;

                static std::string Type()
                {
                    return "TypesEqual";
                }

                // This function checks if the computeInputType of a problem matches the computeInputType of a
                // solution. Because for Float8{_fnuz}/BFloat8{_fnuz}, the computeInputTypeA and computeInputTypeB
                // might be concatenated like this: computeInputTypeAcomputeInputTypeB{_fnuz}, this function
                // includes special logic to inspect types at the concatenation position.
                //
                bool validateComputeType(rocisa::DataType const& problemComputeInputType, bool const isComputeInputTypeA) const
                {
                    using ArrType = std::array<std::pair<rocisa::DataType, rocisa::DataType>, 4>;

                    // computeInputTypeA corresponds to the first type in the concatenated type
                    ArrType const computeInputTypeAMapping =
                    {{
                        {rocisa::DataType::BFloat8_fnuz, rocisa::DataType::BFloat8Float8_fnuz},
                        {rocisa::DataType::Float8_fnuz,  rocisa::DataType::Float8BFloat8_fnuz},
                        {rocisa::DataType::BFloat8, rocisa::DataType::BFloat8Float8},
                        {rocisa::DataType::Float8,  rocisa::DataType::Float8BFloat8}
                    }};

                    // computeInputTypeB corresponds to the second type in the concatenated type
                    ArrType const computeInputTypeBMapping =
                    {{
                        {rocisa::DataType::Float8_fnuz,  rocisa::DataType::BFloat8Float8_fnuz},
                        {rocisa::DataType::BFloat8_fnuz, rocisa::DataType::Float8BFloat8_fnuz},
                        {rocisa::DataType::Float8,  rocisa::DataType::BFloat8Float8},
                        {rocisa::DataType::BFloat8, rocisa::DataType::Float8BFloat8}
                    }};

                    auto validate = [](ArrType const& arr,
                            rocisa::DataType const& t1, rocisa::DataType const& t2){
                          if(t1 == t2)
                              return true;
                          return std::any_of(arr.begin(), arr.end(), [&](const auto& p){
                                  return (p == std::make_pair(t1, t2)) or (p == std::make_pair(t2, t1));
                        });
                    };

                    if(isComputeInputTypeA)
                    {
                        // value[4] is computeInputTypeA
                        return
                            validate(computeInputTypeAMapping, problemComputeInputType, value[4]);
                    }
                    else
                    {
                        // value[5] is computeInputTypeB
                        return
                            validate(computeInputTypeBMapping, problemComputeInputType, value[5]);
                    }
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.a().dataType() == value[0] && problem.b().dataType() == value[1]
                           && problem.c().dataType() == value[2]
                           && problem.d().dataType() == value[3]
                           && problem.computeInputTypeA() == value[4]
                           && problem.computeInputTypeB() == value[5];
                }

                virtual std::string toString() const override
                {
                    return concatenate(this->type(),
                                       "(a:",
                                       value[0],
                                       ", b:",
                                       value[1],
                                       ", c:",
                                       value[2],
                                       ", d:",
                                       value[3],
                                       ", compute input typeA:",
                                       value[4],
                                       ", compute input typeB:",
                                       value[5]);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob_a",
                                        problem.a().dataType(),
                                        "==",
                                        "sol_a",
                                        value[0],
                                        "prob_b",
                                        problem.b().dataType(),
                                        "==",
                                        "sol_b",
                                        value[1],
                                        "prob_c",
                                        problem.c().dataType(),
                                        "==",
                                        "sol_c",
                                        value[2],
                                        "prob_d",
                                        problem.d().dataType(),
                                        "==",
                                        "sol_d",
                                        value[3],
                                        "prob_compute_a",
                                        problem.computeInputTypeA(),
                                        "==",
                                        "sol_compute_a",
                                        value[4],
                                        "prob_compute_b",
                                        problem.computeInputTypeB(),
                                        "==",
                                        "sol_compute_b",
                                        value[5]);
                }
            };

            struct OperationIdentifierEqual
                : public Predicate_CRTP<OperationIdentifierEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                OperationIdentifierEqual() = default;

                std::string value;

                static std::string Type()
                {
                    return "OperationIdentifierEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.operationIdentifier() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.operationIdentifier(), "==", "sol", value);
                }
            };

            struct BufferLoadOffsetLimitCheck
                : public Predicate_CRTP<BufferLoadOffsetLimitCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                BufferLoadCheckPacket value;

                BufferLoadOffsetLimitCheck() = default;
                BufferLoadOffsetLimitCheck(BufferLoadCheckPacket value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "BufferLoadOffsetLimitCheck";
                }

                // The min operator is used to handle cases where size_M/size_K is smaller than the value.depthUorMT0
                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    const uint64_t TWO_POW_32 = 4294967296;
                    return multiplyElementSize((problem.a().strides()[1] * std::min(value.depthUorMT0, problem.a().sizes()[1]) + value.shiftPtrElemA),
                                   problem.a().elementBytes())
                               < TWO_POW_32
                           && multiplyElementSize((problem.b().strides()[1] * std::min(value.depthUorMT1, problem.b().sizes()[1]) + value.shiftPtrElemB)
                                      ,problem.b().elementBytes())
                                  < TWO_POW_32;
                }

                virtual std::string toString() const override
                {
                    return concatenate(this->type(),
                                       "(DU/MT0:",
                                       value.depthUorMT0,
                                       ", DU/MT1:",
                                       value.depthUorMT1,
                                       ", ShiftPtrPadElementA:",
                                       value.shiftPtrElemA,
                                       ", ShiftPtrPadElementB:",
                                       value.shiftPtrElemB,
                                       ")");
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "A:(" << problem.a().strides()[1] << "*" << value.depthUorMT0 << "+"
                            << value.shiftPtrElemA << ")*" << problem.a().elementBytes()
                            << "<2^32, B:(" << problem.b().strides()[1] << "*" << value.depthUorMT1
                            << "+" << value.shiftPtrElemB << ")*" << problem.b().elementBytes()
                            << "<2^32";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct BufferLoadOffsetLimitCheck_Beta
                : public Predicate_CRTP<BufferLoadOffsetLimitCheck_Beta, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                size_t value;

                BufferLoadOffsetLimitCheck_Beta() = default;
                BufferLoadOffsetLimitCheck_Beta(size_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "BufferLoadOffsetLimitCheck_Beta";
                }

                // The min operator is used to handle cases where size_N is smaller than the value(usually is MacroTile1)
                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.c().empty() || problem.beta() == 0)
                    {
                        return true;
                    }
                    else
                    {
                        const uint64_t TWO_POW_32 = 4294967296;
                        return multiplyElementSize(problem.c().strides()[1] * std::min(value, problem.c().sizes()[1]), problem.c().elementBytes())
                               < TWO_POW_32;
                    }
                }

                virtual std::string toString() const override
                {
                    return concatenate(this->type(), "(MT1:", value, ")");
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "C:" << problem.c().strides()[1] << "*"
                            << problem.c().elementBytes() << "*" << value << "<2^32";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // PrefetchGL2SAddr holds each lane's offset into the GL2 prefetch
            // footprint in one VGPR. The kernel computes it in elements with
            // unsigned 32-bit math, then scales it to bytes. The byte offset is
            // signed, so it must fit in 31 bits; the elements may use all 32. MX
            // scales and TLU metadata step by the whole free size per row, so for a
            // K-contiguous A or B they can overflow while the data offset fits.
            struct GL2PrefetchSAddrOffsetLimitCheck
                : public Predicate_CRTP<GL2PrefetchSAddrOffsetLimitCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                GL2PrefetchSAddrCheckPacket value;

                GL2PrefetchSAddrOffsetLimitCheck() = default;
                GL2PrefetchSAddrOffsetLimitCheck(GL2PrefetchSAddrCheckPacket value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "GL2PrefetchSAddrOffsetLimitCheck";
                }

                // Last row of the perpendicular extent plus the last coalesced
                // element. The kernel clamps both extents to the tensor edge along
                // a free dimension, but not the perpendicular one along K.
                static size_t maxOffsetElements(TensorDescriptor const& tensor,
                                                bool                    tlu,
                                                size_t                  depthU,
                                                size_t                  clusterMT)
                {
                    size_t perp = tlu ? depthU : std::min(clusterMT, tensor.sizes()[1]);
                    size_t coal = tlu ? std::min(clusterMT, tensor.sizes()[0]) : depthU;
                    if(perp == 0 || coal == 0)
                        return 0;
                    return (perp - 1) * tensor.strides()[1] + (coal - 1);
                }

                // A swizzled operand (TN only) stores blocks of 16 free-dimension rows,
                // each K long with K padded to 64 bytes. A block's DepthU slice is
                // contiguous, and the kernel prefetches the last block whole even if
                // the tensor fills only part of it.
                static size_t maxSwizzledOffsetElements(size_t freeSize,
                                                        size_t boundSize,
                                                        size_t depthU,
                                                        size_t clusterMT,
                                                        float  elementBytes)
                {
                    constexpr size_t blockRows = 16;
                    constexpr size_t padBytes  = 64;
                    size_t           rows      = std::min(clusterMT, freeSize);
                    if(rows == 0 || boundSize == 0 || depthU == 0)
                        return 0;
                    size_t padK    = static_cast<size_t>(padBytes / elementBytes);
                    size_t paddedK = (boundSize + padK - 1) / padK * padK;
                    return (rows - 1) / blockRows * blockRows * paddedK + blockRows * depthU - 1;
                }

                // Scales are stored K-block-major whatever the data layout: a row
                // holds mxUnit scales for each of the ceil(Size / MXBlockFree)
                // scale rows, and the tile spans DepthU / MatrixInstK rows. The
                // coalesced index stops at the cluster's scale rows and the edge.
                static size_t maxScaleOffsetElements(size_t freeSize,
                                                     size_t depthU,
                                                     size_t matrixInstK,
                                                     size_t mxBlock,
                                                     size_t mxBlockFree,
                                                     size_t clusterMT)
                {
                    if(mxBlock == 0 || matrixInstK == 0 || freeSize == 0 || clusterMT == 0)
                        return 0;
                    size_t perp = depthU / matrixInstK;
                    if(perp == 0)
                        return 0;
                    size_t mxTile = std::max<size_t>(1, mxBlockFree);
                    size_t mxUnit = std::max<size_t>(1, matrixInstK / mxBlock);
                    size_t pitch  = (freeSize + mxTile - 1) / mxTile * mxUnit;
                    // Scale rows one cluster can touch, including a tile that
                    // starts partway through a row (see mxTdmTileM).
                    size_t maxPhase = mxTile - std::gcd(clusterMT, mxTile);
                    size_t cluster  = (maxPhase + clusterMT + mxTile - 1) / mxTile * mxUnit;
                    size_t coal     = std::min(cluster, pitch - mxUnit + 1);
                    return (perp - 1) * pitch + (coal - 1);
                }

                static bool offsetFits(size_t elements, float elementBytes)
                {
                    const uint64_t TWO_POW_31 = 2147483648;
                    const uint64_t TWO_POW_32 = 4294967296;
                    return elements < TWO_POW_32
                           && multiplyElementSize(elements, elementBytes) < TWO_POW_31;
                }

                // The kernel walks the sparse operand with the compressed strides.
                static TensorDescriptor const& tensorA(ContractionProblemGemm const& problem)
                {
                    return problem.sparse() == 1 ? problem.compressed() : problem.a();
                }

                static TensorDescriptor const& tensorB(ContractionProblemGemm const& problem)
                {
                    return problem.sparse() == 2 ? problem.compressed() : problem.b();
                }

                size_t maxOffsetA(ContractionProblemGemm const& problem) const
                {
                    if(problem.swizzleTensorA())
                        return maxSwizzledOffsetElements(problem.freeSizeA(0),
                                                         problem.boundSize(0),
                                                         value.depthUA,
                                                         value.clusterMT0,
                                                         problem.a().elementBytes());
                    return maxOffsetElements(
                        tensorA(problem), value.tluA, value.depthUA, value.clusterMT0);
                }

                size_t maxOffsetB(ContractionProblemGemm const& problem) const
                {
                    if(problem.swizzleTensorB())
                        return maxSwizzledOffsetElements(problem.freeSizeB(0),
                                                         problem.boundSize(0),
                                                         value.depthUB,
                                                         value.clusterMT1,
                                                         problem.b().elementBytes());
                    return maxOffsetElements(
                        tensorB(problem), value.tluB, value.depthUB, value.clusterMT1);
                }

                size_t maxOffsetMXSA(ContractionProblemGemm const& problem) const
                {
                    return maxScaleOffsetElements(problem.freeSizeA(0),
                                                  value.depthU,
                                                  value.matrixInstK,
                                                  value.mxBlockA,
                                                  value.mxBlockFreeA,
                                                  value.clusterMT0);
                }

                size_t maxOffsetMXSB(ContractionProblemGemm const& problem) const
                {
                    return maxScaleOffsetElements(problem.freeSizeB(0),
                                                  value.depthU,
                                                  value.matrixInstK,
                                                  value.mxBlockB,
                                                  value.mxBlockFreeB,
                                                  value.clusterMT1);
                }

                bool checksMetadata(ContractionProblemGemm const& problem) const
                {
                    return value.metadata && problem.sparse() != 0;
                }

                size_t maxOffsetMetadata(ContractionProblemGemm const& problem) const
                {
                    if(!checksMetadata(problem))
                        return 0;
                    return maxOffsetElements(problem.metadata(),
                                             value.tluMetadata,
                                             value.depthUMetadata,
                                             value.clusterMTMetadata);
                }

                // A problem without scales has no scale tensor; E8M0 is one byte.
                static float scaleBytes(TensorDescriptor const& scales)
                {
                    return scales.dimensions() > 0 ? scales.elementBytes() : 1.0f;
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return offsetFits(maxOffsetA(problem), problem.a().elementBytes())
                           && offsetFits(maxOffsetB(problem), problem.b().elementBytes())
                           && offsetFits(maxOffsetMXSA(problem), scaleBytes(problem.mxsa()))
                           && offsetFits(maxOffsetMXSB(problem), scaleBytes(problem.mxsb()))
                           && (!checksMetadata(problem)
                               || offsetFits(maxOffsetMetadata(problem),
                                             problem.metadata().elementBytes()));
                }

                virtual std::string toString() const override
                {
                    return concatenate(this->type(),
                                       "(TLUA:",
                                       value.tluA,
                                       ", TLUB:",
                                       value.tluB,
                                       ", DUA:",
                                       value.depthUA,
                                       ", DUB:",
                                       value.depthUB,
                                       ", ClusterMT0:",
                                       value.clusterMT0,
                                       ", ClusterMT1:",
                                       value.clusterMT1,
                                       ", DU:",
                                       value.depthU,
                                       ", MIK:",
                                       value.matrixInstK,
                                       ", MXBlockA:",
                                       value.mxBlockA,
                                       ", MXBlockB:",
                                       value.mxBlockB,
                                       ", MXBlockFreeA:",
                                       value.mxBlockFreeA,
                                       ", MXBlockFreeB:",
                                       value.mxBlockFreeB,
                                       ", Metadata:",
                                       value.metadata,
                                       ", TLUMetadata:",
                                       value.tluMetadata,
                                       ", DUMetadata:",
                                       value.depthUMetadata,
                                       ", ClusterMTMetadata:",
                                       value.clusterMTMetadata,
                                       ")");
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool               rv = (*this)(problem);
                    std::ostringstream details;
                    details << "A:" << maxOffsetA(problem) << "*" << problem.a().elementBytes()
                            << "<2^31, B:" << maxOffsetB(problem) << "*"
                            << problem.b().elementBytes()
                            << "<2^31, MXSA:" << maxOffsetMXSA(problem) << "*"
                            << scaleBytes(problem.mxsa())
                            << "<2^31, MXSB:" << maxOffsetMXSB(problem) << "*"
                            << scaleBytes(problem.mxsb()) << "<2^31";
                    if(checksMetadata(problem))
                        details << ", Metadata:" << maxOffsetMetadata(problem) << "<2^31";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct BufferStoreOffsetLimitCheck
                : public Predicate_CRTP<BufferStoreOffsetLimitCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                size_t value;

                BufferStoreOffsetLimitCheck() = default;
                BufferStoreOffsetLimitCheck(size_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "BufferStoreOffsetLimitCheck";
                }

                // Each BufferStore=True kernel writes D through a buffer resource
                // descriptor whose 32-bit num_records field bounds every store: an
                // offset at or past it is discarded by the hardware without raising a
                // fault. allocPostLoopSrd in KernelWriterAssembly.py programs that
                // field with the BufferOOB sentinel, so this threshold has to be the
                // same number the generator emits. When it is larger, this predicate
                // reports a shape as supported that the kernel will only partly write.
                //
                // That agreement only holds for generated kernels. A hand-written
                // kernel under Tensile/CustomKernels sets its own BufferOOB and
                // nothing checks it against this value, so adding or changing one
                // means confirming by hand that its sentinel is at least this large.
                // A kernel with a smaller sentinel drops stores this predicate admits.
                static constexpr uint64_t BufferOOBBytes = 0xfffff000ull;

                // Each workgroup re-bases the descriptor along N before storing (see
                // computeStoreSrdStart), so the extent that has to fit is one
                // MacroTile1 of columns rather than all of D. min() covers the case
                // where N is smaller than MacroTile1.
                static uint64_t storeExtentBytes(ContractionProblemGemm const& problem, size_t value)
                {
                    return multiplyElementSize(
                        problem.d().strides()[1] * std::min(value, problem.d().sizes()[1]),
                        problem.d().elementBytes());
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return storeExtentBytes(problem, value) < BufferOOBBytes;
                }

                virtual std::string toString() const override
                {
                    return concatenate(this->type(), "(MT1:", value, ")");
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    // Reports the same quantity operator() compares, including the
                    // min() against N. Reading strides()[1] * value directly would
                    // print a larger number than the one that decided the result
                    // whenever N is below MacroTile1.
                    details << "D:" << storeExtentBytes(problem, value) << "<0x" << std::hex
                            << BufferOOBBytes << std::dec;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // Every tensor the kernel addresses must fit one buffer descriptor.
            //
            // BufferLoad/StoreOffsetLimitCheck bound a tile's extent, because a
            // generated kernel re-bases its descriptor per workgroup. A kernel that
            // programs num_records once over the whole tensor has no such bound: at
            // 4 GiB the 32-bit field wraps, after which loads read back 0 and stores
            // are dropped, so the launch succeeds and the answer is wrong. The
            // rocRoller-on path rejects these problems in
            // RocRollerGemmKernel::exceedsBufferAddressingLimit; this is the
            // counterpart for checked-in rocRoller kernels, which the off path
            // reaches through the solution library instead.
            //
            // The extent is max(stride[i] * size[i]) over dimensions of size > 1,
            // not the tight totalAllocatedElements: the kernel programs
            // num_records from the stride product, so leading-dimension padding
            // counts in full. That, and counting the scale tensors, makes this
            // stricter than the rocRoller-on check, which counts packed extents
            // only. A size-1 dimension (the batch of a single-batch call) never
            // advances the address, so its stride does not count.
            struct BufferAddressingLimitCheck
                : public Predicate_CRTP<BufferAddressingLimitCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                BufferAddressingLimitCheck() = default;

                static std::string Type()
                {
                    return "BufferAddressingLimitCheck";
                }

                static constexpr uint64_t MaxBufferBytes = uint64_t(1) << 32; // 4 GiB

                // The scale tensors are empty when the problem is not block-scaled,
                // which makes their extent 0 and the test vacuous.
                static uint64_t largestTensorBytes(ContractionProblemGemm const& problem)
                {
                    static constexpr ContractionProblemGemm::TENSOR addressed[]
                        = {ContractionProblemGemm::TENSOR::A,
                           ContractionProblemGemm::TENSOR::B,
                           ContractionProblemGemm::TENSOR::C,
                           ContractionProblemGemm::TENSOR::D,
                           ContractionProblemGemm::TENSOR::MXSA,
                           ContractionProblemGemm::TENSOR::MXSB};

                    uint64_t largest = 0;
                    for(auto which : addressed)
                    {
                        auto const& t = problem.tensor(which);
                        for(size_t i = 0; i < t.sizes().size(); i++)
                        {
                            if(t.sizes()[i] <= 1)
                                continue;
                            largest = std::max<uint64_t>(
                                largest,
                                multiplyElementSize(t.strides()[i] * t.sizes()[i],
                                                    t.elementBytes()));
                        }
                    }
                    return largest;
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return largestTensorBytes(problem) < MaxBufferBytes;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "largest_tensor_bytes",
                                        largestTensorBytes(problem),
                                        "<",
                                        "max",
                                        MaxBufferBytes);
                }
            };

            struct WorkgroupNumberCheck
                : public Predicate_CRTP<WorkgroupNumberCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = true,
                    HasValue = true
                };
                size_t             index;
                std::array<int, 3> value;

                WorkgroupNumberCheck() = default;
                WorkgroupNumberCheck(size_t index, std::array<int, 3> value)
                    : index(index)
                    , value(value)
                {
                }

// If the number is larger than 2^24, it may lose precision when converted into fp32.
// TODO: REMOVE custom kernel, then REMOVE the behavior that compressed 3 DIM workgroups into 1 DIM
#define MAX_WORKGROUP_NUMBER 16777216
                static std::string Type()
                {
                    return "WorkgroupNumberCheck";
                }
                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    int16_t gsu = problem.getParams().gsu() != 0 ? problem.getParams().gsu() : value[2];
                    // auto gsu will consider workgroup number, so bypassed
                    if(gsu == -1)
                        return 1;

                    gsu = gsu > 1 ? gsu : 1;
                    return (std::ceil(static_cast<float>(problem.freeSizeA(0)) / value[0])
                            * std::ceil(static_cast<float>(problem.freeSizeB(0)) / value[1]) * gsu
                            * problem.batchSize(0))
                           <= MAX_WORKGROUP_NUMBER;
                }
                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    int16_t gsu = problem.getParams().gsu() != 0 ? problem.getParams().gsu() : value[2];
                    if(gsu == -1)
                    {
                        bool rv = (*this)(problem);
                        PredicateDebugger::printRow(stream, rv, this->type(), "auto gsu (bypassed)");
                        return rv;
                    }
                    gsu                 = gsu > 1 ? gsu : 1;
                    int workgroupNumber = std::ceil(static_cast<float>(problem.freeSizeA(0)) / value[0])
                                          * std::ceil(static_cast<float>(problem.freeSizeB(0)) / value[1])
                                          * gsu * problem.batchSize(0);
                    return debugEvalCmp(problem, stream, "wg_num", workgroupNumber, "<=", "max", MAX_WORKGROUP_NUMBER);
                }
            };

            struct PersistentKernelCheck
                : public Predicate_CRTP<PersistentKernelCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                PersistentKernelCheck() = default;

                static std::string Type()
                {
                    return "PersistentKernelCheck";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.getPersistentKernelEligibility();
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    PredicateDebugger::printRow(
                        stream, rv, this->type(), rv ? "eligible" : "not eligible");
                    return rv;
                }
            };

            struct GlobalSplitUCheckMinK
                : public Predicate_CRTP<GlobalSplitUCheckMinK, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };

                std::array<int, 2> value;

                GlobalSplitUCheckMinK() = default;
                GlobalSplitUCheckMinK(std::array<int, 2> value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "GlobalSplitUCheckMinK";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    size_t minK
                        = (problem.getParams().gsu() != 0 ? problem.getParams().gsu() : value[1]);
                    // auto gsu will consider MinK, so bypassed
                    if(minK == -1)
                        return 1;
                    if(minK == 1)
                        minK = 0;
                    minK *= value[0];
                    return problem.boundSize(0) >= minK;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    size_t gsu = (problem.getParams().gsu() != 0 ? problem.getParams().gsu() : value[1]);
                    if(gsu == static_cast<size_t>(-1))
                    {
                        bool rv = (*this)(problem);
                        PredicateDebugger::printRow(stream, rv, this->type(), "auto gsu (bypassed)");
                        return rv;
                    }
                    size_t minK = (gsu == 1) ? 0 : gsu * value[0];
                    return debugEvalCmp(problem, stream, "prob", problem.boundSize(0), ">=", "sol", minK);
                }
            };

            struct CDStridesEqual : public Predicate_CRTP<CDStridesEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                CDStridesEqual() = default;

                static std::string Type()
                {
                    return "CDStridesEqual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.c().strides() == problem.d().strides();
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob_c_stride",
                                        problem.c().strides(),
                                        "==",
                                        "prob_d_stride",
                                        problem.d().strides());
                }
            };

            struct StridedBatchedEqual
                : public Predicate_CRTP<StridedBatchedEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                StridedBatchedEqual() = default;
                StridedBatchedEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "StridedBatched";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.stridedBatched() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.stridedBatched(), "==", "sol", value);
                }
            };

            struct GroupedGemmEqual
                : public Predicate_CRTP<GroupedGemmEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                GroupedGemmEqual() = default;
                GroupedGemmEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "GroupedGemm";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.groupedGemm() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.groupedGemm(), "==", "sol", value);
                }
            };

            struct CUEfficiency : public Predicate_CRTP<CUEfficiency, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                CUEfficiency() = default;

                static std::string Type()
                {
                    return "CUEfficiency";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.performanceMetric() == PerformanceMetric::CUEfficiency)
                    {
                        return true;
                    }
                    else if(problem.performanceMetric() == PerformanceMetric::Auto)
                    {
                        // True if total flops below a constant threshold
                        // Current threshold chosen naively as the flops for a
                        // 1500x1500 square matrix multiply
                        return problem.flopCount() < size_t(1500ll * 1500ll * 1500ll * 2);
                    }
                    else
                    {
                        return false;
                    }
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    if(problem.performanceMetric() == PerformanceMetric::CUEfficiency)
                        details << "metric=CUEfficiency";
                    else if(problem.performanceMetric() == PerformanceMetric::Auto)
                        details << "metric=Auto, flopCount=" << problem.flopCount();
                    else
                        details << "metric=other (not CUEfficiency or Auto)";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct ExperimentalStreamK
                : public Predicate_CRTP<ExperimentalStreamK, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                ExperimentalStreamK() = default;

                static std::string Type()
                {
                    return "ExperimentalStreamK";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (problem.performanceMetric() == PerformanceMetric::ExperimentalStreamK);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.performanceMetric(),
                                        "==",
                                        "sol: PerformanceMetric::ExperimentalStreamK",
                                        PerformanceMetric::ExperimentalStreamK);
                }
            };

            struct ExperimentalMLP : public Predicate_CRTP<ExperimentalMLP, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                ExperimentalMLP() = default;
                static std::string Type()
                {
                    return "ExperimentalMLP";
                }
                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return (problem.performanceMetric() == PerformanceMetric::ExperimentalMLP);
                }
                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.performanceMetric(),
                                        "==",
                                        "sol: PerformanceMetric::ExperimentalMLP",
                                        PerformanceMetric::ExperimentalMLP);
                }
            };

            struct EqualityMatching
                : public Predicate_CRTP<EqualityMatching, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                EqualityMatching() = default;

                static std::string Type()
                {
                    return "EqualityMatching";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    stream << "Searching " << this->type() << " Library..." << std::endl;
                    return rv;
                }
            };

            struct RangeMatching
                : public Predicate_CRTP<RangeMatching, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                RangeMatching() = default;

                static std::string Type()
                {
                    return "RangeMatching";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    stream << "Searching " << this->type() << " Library..." << std::endl;
                    return rv;
                }
            };


            struct FreeSizeMatching
                : public Predicate_CRTP<FreeSizeMatching, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                FreeSizeMatching() = default;

                static std::string Type()
                {
                    return "FreeSizeMatching";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    stream << "Searching " << this->type() << " Library..." << std::endl;
                    return rv;
                }
            };

            struct PredictionMatching : public Predicate_CRTP<PredictionMatching, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                PredictionMatching() = default;

                static std::string Type()
                {
                    return "PredictionMatching";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    PredicateDebugger::printRow(stream, rv, this->type());
                    return rv;
                }
            };

            struct GridBasedMatching
                : public Predicate_CRTP<GridBasedMatching, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };

                GridBasedMatching() = default;

                static std::string Type()
                {
                    return "GridBasedMatching";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    PredicateDebugger::printRow(stream, rv, this->type());
                    return rv;
                }
            };

            /// Inclusive bounds {M_min, M_max, N_min, N_max, batch_min, batch_max, K_min, K_max};
            /// -1 leaves that side unbounded.
            using MeshRegion = std::array<int64_t, 8>;

            struct MeshBasedMatching
                : public Predicate_CRTP<MeshBasedMatching, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                /// Regions where the mesh is active; empty means every problem.
                std::vector<MeshRegion> regions;

                MeshBasedMatching() = default;
                MeshBasedMatching(std::vector<MeshRegion> regions)
                    : regions(std::move(regions))
                {
                }

                static std::string Type()
                {
                    return "MeshBasedMatching";
                }

                static bool inRegion(MeshRegion const& r, std::array<int64_t, 4> const& p)
                {
                    for(size_t d = 0; d < p.size(); ++d)
                    {
                        if(r[2 * d] != -1 && p[d] < r[2 * d])
                            return false;
                        if(r[2 * d + 1] != -1 && p[d] > r[2 * d + 1])
                            return false;
                    }
                    return true;
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(!Debug::Instance().useMeshBasedLibrary())
                        return false;

                    if(regions.empty())
                        return true;

                    std::array<int64_t, 4> p{static_cast<int64_t>(problem.freeSizeA(0)),
                                             static_cast<int64_t>(problem.freeSizeB(0)),
                                             static_cast<int64_t>(problem.batchSize(0)),
                                             static_cast<int64_t>(problem.boundSize(0))};
                    for(auto const& r : regions)
                        if(inRegion(r, p))
                            return true;
                    return false;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);

                    std::ostringstream details;
                    for(auto const& r : regions)
                    {
                        details << "[";
                        streamJoin(details, r, ", ");
                        details << "]";
                    }
                    PredicateDebugger::printRow(
                        stream, rv, this->type(), regions.empty() ? "all sizes" : details.str());
                    return rv;
                }
            };

            struct UseGradientEqual
                : public Predicate_CRTP<UseGradientEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                UseGradientEqual() = default;
                UseGradientEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseGradient";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.useGradient() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.useGradient(), "==", "sol", value);
                }
            };

            // Activation
            struct ActivationCheck : public Predicate_CRTP<ActivationCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                ActivationType value;

                ActivationCheck() = default;
                ActivationCheck(ActivationType value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "Activation";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(value == ActivationType::All)
                        return true;
                    // Only a bespoke kernel is built for a single activation. It has no "no
                    // activation" path and no other activation: it runs only calls asking for
                    // exactly this one, directly or through All / Hipblaslt_all plus the
                    // activation enum (what hipBLASLt sends).
                    if(isSingleActivationType(value))
                        return problem.activationType() == value
                               || ((problem.activationType() == ActivationType::All
                                    || problem.activationType() == ActivationType::Hipblaslt_all)
                                   && problem.getParams().activationEnum() == value);
                    if(problem.activationType() == value
                       || problem.activationType() == ActivationType::None)
                        return true;
                    if(value == ActivationType::Hipblaslt_all
                       && (problem.activationType() == ActivationType::DGelu
                           || problem.activationType() == ActivationType::DRelu
                           || problem.activationType() == ActivationType::Gelu
                           || problem.activationType() == ActivationType::Relu
                           || problem.activationType() == ActivationType::Silu
                           || problem.activationType() == ActivationType::Clamp))
                        return true;

                    return false;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    if(isSingleActivationType(value))
                    {
                        // The enum decides the match for All / Hipblaslt_all calls.
                        bool               rv = (*this)(problem);
                        std::ostringstream details;
                        details << "prob=" << ToString(problem.activationType())
                                << ", probEnum=" << ToString(problem.getParams().activationEnum())
                                << ", sol=" << ToString(value);
                        PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                        return rv;
                    }
                    return debugEvalCmp(
                        problem, stream, "prob", problem.activationType(), "==", "sol", value);
                }
            };

            struct ActivationEnumWhiteList
                : public Predicate_CRTP<ActivationEnumWhiteList, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                ActivationEnumWhiteList() = default;

                std::vector<ActivationType> value;

                static std::string Type()
                {
                    return "ActivationEnumWhiteList";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.activationType() == ActivationType::All
                       || problem.activationType() == ActivationType::Hipblaslt_all)
                    {
                        for(size_t i = 0; i < value.size(); i++)
                        {
                            if(value[i] == problem.getParams().activationEnum())
                            {
                                return true;
                            }
                        }
                        return false;
                    }
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "supported=[";
                    for(size_t i = 0; i < value.size(); i++)
                    {
                        details << ToString(value[i]);
                        if(i < value.size() - 1)
                            details << ", ";
                    }
                    details << "], prob=" << ToString(problem.getParams().activationEnum());
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct ActivationComputeTypeEqual
                : public Predicate_CRTP<ActivationComputeTypeEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                rocisa::DataType value;

                ActivationComputeTypeEqual() = default;
                ActivationComputeTypeEqual(rocisa::DataType value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "ActivationComputeType";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.activationType() == ActivationType::None)
                        return true;
                    return problem.activationComputeType() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    if(problem.activationType() != ActivationType::None)
                        return debugEvalCmp(problem,
                                            stream,
                                            "prob",
                                            problem.activationComputeType(),
                                            "==",
                                            "sol",
                                            value);
                    return rv;
                }
            };

            struct ActivationNoGuardEqual
                : public Predicate_CRTP<ActivationNoGuardEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                ActivationNoGuardEqual() = default;
                ActivationNoGuardEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "ActivationNoGuard";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.activationNoGuard() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.activationNoGuard(), "==", "sol", value);
                }
            };

            struct UseBiasCheck : public Predicate_CRTP<UseBiasCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                UseBiasCheck() = default;
                UseBiasCheck(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseBias";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return !problem.useBias() || value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.useBias() << ", sol_supports=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // Requirement of a bespokeNarrowing solution with UseBias != 0: the problem must
            // use bias (UseBiasCheck alone accepts a problem without it). Written only for
            // such solutions, so stock library files are unchanged.
            struct BiasPresentCheck : public Predicate_CRTP<BiasPresentCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = false
                };
                static std::string Type()
                {
                    return "BiasPresent";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.useBias();
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool               rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.useBias() << ", sol_requires=1";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct UseGateResidualCheck
                : public Predicate_CRTP<UseGateResidualCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                UseGateResidualCheck() = default;
                UseGateResidualCheck(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseGateResidual";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return !problem.useGateResidual() || value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.useGateResidual() << ", sol_supports=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct UseEEqual : public Predicate_CRTP<UseEEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                UseEEqual() = default;
                UseEEqual(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseE";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.useE() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.useE(), "==", "sol", value);
                }
            };

            struct DataTypeEEqual : public Predicate_CRTP<DataTypeEEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                rocisa::DataType value;

                DataTypeEEqual() = default;
                DataTypeEEqual(rocisa::DataType value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "DataTypeE";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.useE())
                    {
                        return problem.e().dataType() == value;
                    }
                    return true;
                }

                virtual std::string toString() const override
                {
                    return concatenate(this->type(), "(e:", value);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    debugEvalCmp(
                        problem, stream, "prob_e", problem.e().dataType(), "==", "sol_e", value);
                    return rv;
                }
            };

            struct UseScaleABCheck : public Predicate_CRTP<UseScaleABCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                std::string value;

                UseScaleABCheck() = default;
                UseScaleABCheck(std::string value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseScaleAB";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.useScaleAB().empty() || (problem.useScaleAB() == value);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.useScaleAB() << ", sol_supports=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct UseScaleCDCheck : public Predicate_CRTP<UseScaleCDCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                UseScaleCDCheck() = default;
                UseScaleCDCheck(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseScaleCD";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return !problem.useScaleCD() || value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.useScaleCD() << ", sol_supports=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct UseScaleAlphaVecCheck
                : public Predicate_CRTP<UseScaleAlphaVecCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                UseScaleAlphaVecCheck() = default;
                UseScaleAlphaVecCheck(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "UseScaleAlphaVec";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return !problem.useScaleAlphaVec() || (problem.useScaleAlphaVec() & value);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.useScaleAlphaVec() << ", sol_supports=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct BiasDataTypeWhiteList
                : public Predicate_CRTP<BiasDataTypeWhiteList, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                BiasDataTypeWhiteList() = default;

                std::vector<rocisa::DataType> value;

                static std::string Type()
                {
                    return "BiasDataTypeWhiteList";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.useBias())
                    {
                        for(size_t i = 0; i < value.size(); i++)
                        {
                            if(value[i] == problem.bias().dataType())
                            {
                                return true;
                            }
                        }
                        return false;
                    }
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "supported_types=[";
                    for(size_t i = 0; i < value.size(); i++)
                    {
                        details << ToString(value[i]);
                        if(i < value.size() - 1)
                            details << ", ";
                    }
                    details << "]";
                    if(problem.useBias())
                        details << ", prob_type=" << ToString(problem.bias().dataType());
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct GateResidualDataTypeWhiteList
                : public Predicate_CRTP<GateResidualDataTypeWhiteList, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                GateResidualDataTypeWhiteList() = default;

                std::vector<rocisa::DataType> value;

                static std::string Type()
                {
                    return "GateResidualDataTypeWhiteList";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(problem.useGateResidual())
                    {
                        for(size_t i = 0; i < value.size(); i++)
                        {
                            if(value[i] == problem.gateResidual().dataType())
                            {
                                return true;
                            }
                        }
                        return false;
                    }
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "supported_types=[";
                    for(size_t i = 0; i < value.size(); i++)
                    {
                        details << ToString(value[i]);
                        if(i < value.size() - 1)
                            details << ", ";
                    }
                    details << "]";
                    if(problem.useGateResidual())
                        details << ", prob_type=" << ToString(problem.gateResidual().dataType());
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct BiasSrcWhiteList
                : public Predicate_CRTP<BiasSrcWhiteList, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                BiasSrcWhiteList() = default;

                // This is actually the index of the problem type
                std::vector<int> value;

                static std::string Type()
                {
                    return "BiasSrcWhiteList";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    const int vectorAlphaMode = scaleAlphaVectorMode(problem.useScaleAlphaVec());
                    if(problem.useBias() && vectorAlphaMode
                       && problem.useBias() != vectorAlphaMode)
                        return false;

                    int factorDim = (problem.useBias() == 1) ? 0
                                    : problem.useBias() == 2 ? 1
                                    : problem.useBias() == 3 ? problem.getParams().factorDim()
                                                             : 0;

                    if(problem.useBias())
                    {
                        auto& tensor = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
                        if(tensor.sizes().size() == 0)
                            return false;
                        for(size_t i = 0; i < value.size(); i++)
                        {
                            if(value[i] == static_cast<int>(problem.biasSrc()))
                            {
                                // Check if the length is set correctly.
                                auto& length = tensor.sizes()[0];
                                if(problem.biasSrc() == ContractionProblemGemm::TENSOR::A
                                   || problem.biasSrc() == ContractionProblemGemm::TENSOR::D)
                                {
                                    auto eLength = (problem.useBias() == 1
                                                    || problem.biasSrc()
                                                           != ContractionProblemGemm::TENSOR::D)
                                                       ? problem.d().sizes()[0]
                                                   : (problem.useBias() <= 3)
                                                       ? problem.d().sizes()[factorDim]
                                                       : -1;
                                    if(length < eLength)
                                        return false;
                                }
                                else if(problem.biasSrc() == ContractionProblemGemm::TENSOR::B)
                                {
                                    if(length != problem.d().sizes()[1])
                                        return false;
                                }
                                return true;
                            }
                        }
                        return false;
                    }
                    return true;
                }

                virtual std::string toString() const override
                {
                    std::string biasString = "";
                    for(size_t i = 0; i < value.size(); i++)
                    {
                        biasString += ToString(value[i]) + ", ";
                    }
                    return std::string("The supported bias source are: " + biasString);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    std::ostringstream details;
                    details << "supported_sources=[";
                    for(size_t i = 0; i < value.size(); i++)
                    {
                        details << value[i];
                        if(i < value.size() - 1)
                            details << ", ";
                    }
                    details << "]";
                    if(problem.useBias())
                        details << ", bias_src=" << static_cast<int>(problem.biasSrc());
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct Sparse : public Predicate_CRTP<Sparse, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                Sparse() = default;
                Sparse(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "Sparse";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.sparse() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.sparse(), "==", "sol", value);
                }
            };

            struct MetadataLayout : public Predicate_CRTP<MetadataLayout, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                MetadataLayout() = default;
                MetadataLayout(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MetadataLayout";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.metadataLayout() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.metadataLayout(), "==", "sol", value);
                }
            };

            struct SwizzleTensorA : public Predicate_CRTP<SwizzleTensorA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                SwizzleTensorA() = default;
                SwizzleTensorA(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "SwizzleTensorA";
                }

                bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.swizzleTensorA() == value;
                }

                bool debugEval(ContractionProblemGemm const& problem,
                               std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.swizzleTensorA(), "==", "sol", value);
                }
            };

            struct SwizzleTensorB : public Predicate_CRTP<SwizzleTensorB, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                SwizzleTensorB() = default;
                SwizzleTensorB(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "SwizzleTensorB";
                }

                bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.swizzleTensorB() == value;
                }

                bool debugEval(ContractionProblemGemm const& problem,
                               std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.swizzleTensorB(), "==", "sol", value);
                }
            };

            // MX scale layout of the solution. The host does not tell formats below
            // kFirstExactFormat apart, so they match each other; a later format on
            // either side must equal the other side.
            struct MXScaleFormatEquals
                : public Predicate_CRTP<MXScaleFormatEquals, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                static constexpr int kFirstExactFormat = 3;

                int value = 0;

                MXScaleFormatEquals() = default;
                MXScaleFormatEquals(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MXScaleFormatEquals";
                }

                bool operator()(ContractionProblemGemm const& problem) const override
                {
                    if(value < kFirstExactFormat && problem.mxScaleFormat() < kFirstExactFormat)
                        return true;
                    return problem.mxScaleFormat() == value;
                }

                bool debugEval(ContractionProblemGemm const& problem,
                               std::ostream&                 stream) const override
                {
                    bool               rv = (*this)(problem);
                    std::ostringstream details;
                    details << "prob=" << problem.mxScaleFormat() << " matches sol=" << value;
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct FusedA2AEqual : public Predicate_CRTP<FusedA2AEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                FusedA2A value = FusedA2A::Disabled;

                FusedA2AEqual() = default;
                FusedA2AEqual(FusedA2A value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "FusedA2A";
                }

                bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.fusedA2A() == value;
                }

                bool debugEval(ContractionProblemGemm const& problem,
                               std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.fusedA2A(), "==", "sol", value);
                }
            };

            // value is {MacroTile0, COPY_SUBWIN pitch bits, rect_x bits}.
            struct GemmA2AShape : public Predicate_CRTP<GemmA2AShape, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                std::array<int64_t, 3> value;

                GemmA2AShape() = default;
                GemmA2AShape(std::array<int64_t, 3> value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "GemmA2AShape";
                }

                bool fits(ContractionProblemGemm const& problem) const
                {
                    if(problem.fusedA2A() != FusedA2A::GemmA2A)
                        return true;
                    const int64_t world = problem.world();
                    const int64_t am    = problem.fusedA2AExtent();
                    const int64_t mt0   = value[0];
                    if(mt0 <= 0 || world == 0 || am <= 0)
                        return false;
                    for(size_t i = 0; i < problem.batchIndices().size(); i++)
                        if(problem.batchSize(i) != 1)
                            return false;
                    const int64_t m       = problem.freeSizeA(0);
                    const auto&   d       = problem.d();
                    if(d.elementBytes() != 2)
                        return false;
                    const size_t  mStride = d.strides()[problem.freeIndices()[0].d];
                    const size_t  ldd     = d.strides()[problem.freeIndices()[1].d];
                    return am % (mt0 * world) == 0 && m % mt0 == 0 && am <= m
                           && ((am / world) >> 3) < (int64_t(1) << value[2]) && mStride == 1
                           && ldd % 8 == 0 && (ldd >> 3) < (size_t(1) << value[1]);
                }

                bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return fits(problem);
                }

                bool debugEval(ContractionProblemGemm const& problem,
                               std::ostream&                 stream) const override
                {
                    bool               rv = fits(problem);
                    std::ostringstream details;
                    if(problem.fusedA2A() == FusedA2A::GemmA2A)
                    {
                        const auto& d = problem.d();
                        details << "world=" << problem.world() << " am=" << problem.fusedA2AExtent()
                                << " dBytes=" << d.elementBytes() << " m=" << problem.freeSizeA(0)
                                << " MT0=" << value[0]
                                << " mStride=" << d.strides()[problem.freeIndices()[0].d]
                                << " ldd=" << d.strides()[problem.freeIndices()[1].d];
                        for(size_t i = 0; i < problem.batchIndices().size(); i++)
                            details << " batch=" << problem.batchSize(i);
                        details
                            << " (need dBytes == 2, am % (MT0*world) == 0, m % MT0 == 0, am <= m,"
                               " (am/world)>>3 < 2^"
                            << value[2] << ", mStride == 1, ldd % 8 == 0, ldd>>3 < 2^" << value[1]
                            << ", batch == 1)";
                    }
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // value is {MacroTile0, MacroTile1, ClusterDim[0], ClusterDim[1],
            // COPY_SUBWIN pitch bits, rect_x bits}.
            struct GemmRSShape : public Predicate_CRTP<GemmRSShape, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                std::array<int64_t, 6> value;

                GemmRSShape() = default;
                GemmRSShape(std::array<int64_t, 6> value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "GemmRSShape";
                }

                bool fits(ContractionProblemGemm const& problem) const
                {
                    if(problem.fusedA2A() != FusedA2A::GemmRS)
                        return true;
                    const int64_t world = problem.world();
                    const int64_t mt0 = value[0], mt1 = value[1], cs = value[2], ck = value[3];
                    if(world <= 0 || mt0 <= 0 || mt1 <= 0 || cs <= 0 || ck <= 0
                       || problem.batchMode() != ContractionProblemGemm::BATCHMODE::STRIDED)
                        return false;
                    for(size_t i = 0; i < problem.batchIndices().size(); i++)
                        if(problem.batchSize(i) != 1)
                            return false;
                    const auto& d = problem.d();
                    if(d.elementBytes() != 2)
                        return false;
                    const int64_t m       = problem.freeSizeA(0);
                    const int64_t n       = problem.freeSizeB(0);
                    const int64_t bandSet = world * mt1 * ck;
                    const size_t  mStride = d.strides()[problem.freeIndices()[0].d];
                    const size_t  ldd     = d.strides()[problem.freeIndices()[1].d];
                    return n >= bandSet && n % bandSet == 0 && n / bandSet <= 32
                           && m % (mt0 * cs) == 0
                           && mStride == 1 && ldd == size_t(m) && m % 8 == 0
                           && (m >> 3) < (int64_t(1) << value[4])
                           && (m >> 3) < (int64_t(1) << value[5]);
                }

                bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return fits(problem);
                }

                bool debugEval(ContractionProblemGemm const& problem,
                               std::ostream&                 stream) const override
                {
                    bool               rv = fits(problem);
                    std::ostringstream details;
                    if(problem.fusedA2A() == FusedA2A::GemmRS)
                    {
                        const auto& d = problem.d();
                        details << "world=" << problem.world() << " dBytes=" << d.elementBytes()
                                << " m=" << problem.freeSizeA(0) << " n=" << problem.freeSizeB(0)
                                << " MT0=" << value[0] << " MT1=" << value[1] << " Cs=" << value[2]
                                << " Ck=" << value[3]
                                << " mStride=" << d.strides()[problem.freeIndices()[0].d]
                                << " ldd=" << d.strides()[problem.freeIndices()[1].d];
                        for(size_t i = 0; i < problem.batchIndices().size(); i++)
                            details << " batch=" << problem.batchSize(i);
                        details << " (need world >= 1, dBytes == 2, n % (world*MT1*Ck) == 0,"
                                   " 1 <= n / (world*MT1*Ck) <= 32, m % (MT0*Cs) == 0, mStride == 1,"
                                   " ldd == m, m % 8 == 0, m>>3 < 2^"
                                << value[4] << ", m>>3 < 2^" << value[5]
                                << ", batch == 1, strided batch mode)";
                    }
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            // value is the solution's DepthU * A2ASubRounds.
            struct A2AGemmShape : public Predicate_CRTP<A2AGemmShape, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int64_t value;

                A2AGemmShape() = default;
                A2AGemmShape(int64_t value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "A2AGemmShape";
                }

                bool fits(ContractionProblemGemm const& problem) const
                {
                    const int64_t world = problem.world();
                    const int64_t k     = problem.boundSize(0);
                    if(world == 0 || value <= 0 || k <= 0 || problem.getParams().gsuc()
                       || problem.batchMode() != ContractionProblemGemm::BATCHMODE::STRIDED)
                        return false;
                    for(size_t i = 0; i < problem.batchIndices().size(); i++)
                        if(problem.batchSize(i) != 1)
                            return false;
                    auto const&   b        = problem.b();
                    const int64_t rowBytes = (k / world) * (int64_t)b.elementBytes();
                    return problem.fusedA2AExtent() == k && k % (world * value) == 0
                           && rowBytes / 16 <= (1 << 14) && rowBytes % 128 == 0
                           && b.strides()[problem.boundIndices()[0].b] == 1
                           && (int64_t)b.strides()[problem.freeIndicesB()[0].i] == k;
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return fits(problem);
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool               rv = fits(problem);
                    std::ostringstream details;
                    auto const&        b = problem.b();
                    details << "world=" << problem.world() << " K=" << problem.boundSize(0)
                            << " extent=" << problem.fusedA2AExtent()
                            << " N=" << problem.freeSizeB(0) << " DU*S=" << value
                            << " bpeB=" << b.elementBytes()
                            << " strideBK=" << b.strides()[problem.boundIndices()[0].b]
                            << " strideBN=" << b.strides()[problem.freeIndicesB()[0].i]
                            << " gsuc=" << problem.getParams().gsuc()
                            << " batchMode=" << problem.batchMode()
                            << " (need world >= 1, extent == K, K % (world*DU*S) == 0,"
                               " (K/world)*bpeB/16 <= 2^14, (K/world)*bpeB % 128 == 0,"
                               " strideBK == 1, strideBN == K, batch == 1, gsuc == 0,"
                               " batchMode == 0 (strided))";
                    PredicateDebugger::printRow(stream, rv, this->type(), details.str());
                    return rv;
                }
            };

            struct F32XdlMathOpEqual
                : public Predicate_CRTP<F32XdlMathOpEqual, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                rocisa::DataType value;

                F32XdlMathOpEqual() = default;
                F32XdlMathOpEqual(rocisa::DataType value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "F32XdlMathOp";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.f32XdlMathOp() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.f32XdlMathOp(), "==", "sol", value);
                }
            };

            struct SupportDeviceUserArguments
                : public Predicate_CRTP<SupportDeviceUserArguments, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                SupportDeviceUserArguments() = default;
                SupportDeviceUserArguments(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "SupportDeviceUserArguments";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    // Currently some solutions in gemm cannot enable this feature because lack of sgpr.
                    if(problem.getUseDeviceUserArguments() && problem.groupedGemm())
                        return problem.getUseDeviceUserArguments() == value;
                    return true;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    bool rv = (*this)(problem);
                    if(problem.getUseDeviceUserArguments())
                        return debugEvalCmp(problem,
                                            stream,
                                            "prob",
                                            problem.getUseDeviceUserArguments(),
                                            "==",
                                            "sol",
                                            value);
                    return rv;
                }
            };

            struct WorkgroupMappingXCCCheck
                : public Predicate_CRTP<WorkgroupMappingXCCCheck, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                // value = [XCC, XCCG]. This is the only serialized field.
                //
                // cuCount and processor are the device the predicate is evaluated
                // against. They are not written. They are captured on the first
                // evaluation that reads them, not when the predicate is constructed.
                // Loading or writing a library parses predicates and does not
                // evaluate them, so that path does not need a GPU. Evaluating this
                // predicate does, unless value[0] is -1, in which case the check
                // is skipped and no device is queried.
                //
                // The library object is shared by every handle. CachingLibrary
                // evaluates predicates outside its lock, so two threads can enter
                // here together. call_once runs the query on one thread and
                // publishes cuCount and processor to the others. A plain flag
                // let a second thread observe the flag before cuCount was stored
                // and then accept the kernel, because 0 % XCC == 0.
                std::array<int, 2>        value{};
                mutable size_t            cuCount = 0;
                mutable AMDGPU::Processor processor{};
                mutable std::once_flag    deviceQueryOnce;

                /// Generic gfx942 solutions are CU-fallbacks on MI300A (228 CUs, vs 304 for
                /// MI300X) and always launch at WGMXCC=1, but this runs before
                /// setFallbackStatus() marks them, so fallbackStatus() alone misses them.
                bool isMI300A() const
                {
                    static constexpr size_t MI300ACuCount = 228;
                    return processor == AMDGPU::Processor::gfx942 && cuCount == MI300ACuCount;
                }

                /// True when this solution will be launched at WGMXCC=1 regardless of the
                /// XCC baked into it, so the predicate must be evaluated with XCC=1.
                /// On MI300A this is unconditionally true: every solution there takes the
                /// WGMXCC=1 launch path, so isMI300A() short-circuits the whole check.
                bool fallbackXCC(ContractionProblemGemm const& problem) const
                {
                    return problem.getParams().fallbackStatus() || isMI300A();
                }

                WorkgroupMappingXCCCheck() = default;
                explicit WorkgroupMappingXCCCheck(std::array<int, 2> value)
                    : value(value)
                {
                }

                /// Constructor for testing: inject cuCount so selection logic can be
                /// unit-tested without a GPU (e.g. ROCM-2963: 38-CU partition alignment).
                /// Assumes gfx942, so injecting MI300ACuCount exercises isMI300A().
                /// Completes deviceQueryOnce so a later evaluation does not replace
                /// the injected count with the machine's GPU.
                WorkgroupMappingXCCCheck(std::array<int, 2> value, size_t cuCountForTest)
                    : value(value)
                    , cuCount(cuCountForTest)
                    , processor(AMDGPU::Processor::gfx942)
                {
                    std::call_once(deviceQueryOnce, [] {});
                }

                static std::string Type()
                {
                    return "WorkgroupMappingXCCCheck";
                }

            private:
                /// Current device, queried only when an evaluation needs it.
                /// value[0] == -1 never reaches here.
                void captureCuCount() const
                {
                    auto pHardware = hip::GetCurrentDevice();
                    assert(pHardware != nullptr);
                    Hardware const& hardware = *pHardware;
                    AMDGPU const*   pAMDGPU  = dynamic_cast<AMDGPU const*>(&hardware);
                    cuCount   = pAMDGPU->computeUnitCount;
                    processor = pAMDGPU->processor;
                }

                void ensureDeviceState() const
                {
                    std::call_once(deviceQueryOnce, [this] { captureCuCount(); });
                }

                /// A count of 0 is not a device this check can accept. 0 % XCC == 0,
                /// so running the modulo would select a kernel the predicate is
                /// there to reject. The caller skips the solution instead.
                bool deviceHasNoComputeUnits() const
                {
                    return cuCount == 0;
                }

            public:

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    // If XCC == -1, we automatically set it to the number XCCs.
                    // In this case, no predicate is needed and no device is read.
                    if(value[0] == -1)
                        return true;
                    ensureDeviceState();
                    if(deviceHasNoComputeUnits())
                        return false;
                    // NB: If this solution is a cu-fallback for current hardware.
                    // We overwrite the XCC to 1 to make sure this can pass.
                    // But we also have to notice we are passing the correct XCC to kernel.
                    // (i.e. Remember to do param.setWGMXCC(1) when running the kernel)
                    size_t XCC  = fallbackXCC(problem) ? 1 : value[0];
                    size_t XCCG = (value[1] == -1) ? cuCount : value[1];
                    return ((XCC & (XCC - 1)) == 0) && XCCG % XCC == 0;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    if(value[0] == -1)
                        return true;
                    ensureDeviceState();
                    if(deviceHasNoComputeUnits())
                    {
                        PredicateDebugger::printRow(stream, false, Type(), "cuCount == 0");
                        return false;
                    }
                    size_t XCC  = fallbackXCC(problem) ? 1 : value[0];
                    size_t XCCG = (value[1] == -1) ? cuCount : value[1];
                    return debugEvalCmp(problem,
                                        stream,
                                        "WGMXCCG",
                                        XCCG,
                                        "%",
                                        "WGMXCC",
                                        XCC,
                                        "==",
                                        0);
                }
            };

            struct MXBlockA
                : public Predicate_CRTP<MXBlockA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                MXBlockA() = default;
                MXBlockA(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MXBlockA";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.mxBlockA() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.mxBlockA(), "==", "sol", value);
                }
            };

            struct MXBlockB
                : public Predicate_CRTP<MXBlockB, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                MXBlockB() = default;
                MXBlockB(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MXBlockB";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.mxBlockB() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.mxBlockB(), "==", "sol", value);
                }
            };

            // W4A16 group-scale predicates.
            struct ScaleBlockSizeA
                : public Predicate_CRTP<ScaleBlockSizeA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                ScaleBlockSizeA() = default;
                ScaleBlockSizeA(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "ScaleBlockSizeA";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.scaleBlockSizeA() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.scaleBlockSizeA(), "==", "sol", value);
                }
            };

            struct Int4EncodingA : public Predicate_CRTP<Int4EncodingA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                using Encoding = ContractionProblemGemm::Int4Encoding;
                Encoding value = Encoding::Signed;

                Int4EncodingA() = default;
                explicit Int4EncodingA(Encoding value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "Int4EncodingA";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.int4EncodingA() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(problem,
                                        stream,
                                        "prob",
                                        problem.int4EncodingA(),
                                        "==",
                                        "sol",
                                        value);
                }
            };

            struct ScaleZeroPointA
                : public Predicate_CRTP<ScaleZeroPointA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                bool value;

                ScaleZeroPointA() = default;
                ScaleZeroPointA(bool value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "ScaleZeroPointA";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.scaleZeroPointA() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.scaleZeroPointA(), "==", "sol", value);
                }
            };

            // Free-dimension extent of the MX scaling tile. Without these a
            // 128x128 problem could match a 1x128 solution, since MXBlockA/B only
            // constrain the K extent.
            struct MXBlockFreeA
                : public Predicate_CRTP<MXBlockFreeA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                MXBlockFreeA() = default;
                MXBlockFreeA(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MXBlockFreeA";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.mxBlockFreeA() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.mxBlockFreeA(), "==", "sol", value);
                }
            };

            struct MXBlockFreeB
                : public Predicate_CRTP<MXBlockFreeB, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                int value;

                MXBlockFreeB() = default;
                MXBlockFreeB(int value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "MXBlockFreeB";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.mxBlockFreeB() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.mxBlockFreeB(), "==", "sol", value);
                }
            };

            struct DataTypeMXSA
                : public Predicate_CRTP<DataTypeMXSA, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                rocisa::DataType value;

                DataTypeMXSA() = default;
                DataTypeMXSA(rocisa::DataType value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "DataTypeMXSA";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.mxTypeA() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.mxTypeA(), "==", "sol", value);
                }
            };

            struct DataTypeMXSB
                : public Predicate_CRTP<DataTypeMXSB, ContractionProblemGemm>
            {
                enum
                {
                    HasIndex = false,
                    HasValue = true
                };
                rocisa::DataType value;

                DataTypeMXSB() = default;
                DataTypeMXSB(rocisa::DataType value)
                    : value(value)
                {
                }

                static std::string Type()
                {
                    return "DataTypeMXSB";
                }

                virtual bool operator()(ContractionProblemGemm const& problem) const override
                {
                    return problem.mxTypeB() == value;
                }

                virtual bool debugEval(ContractionProblemGemm const& problem,
                                       std::ostream&                 stream) const override
                {
                    return debugEvalCmp(
                        problem, stream, "prob", problem.mxTypeB(), "==", "sol", value);
                }
            };
        } // namespace Contraction

        /**
 * @}
 */
    } // namespace Predicates
} // namespace TensileLite
