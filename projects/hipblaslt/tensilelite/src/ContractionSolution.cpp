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

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/MagicDivision.hpp>
#include <Tensile/RocRollerStreamKGrid.hpp>
#include <Tensile/RocRollerStreamKKernargs.hpp>
#include <Tensile/RocRollerWgmKernargs.hpp>
#include <Tensile/ScaleAlphaVec.hpp>

#include <Tensile/hip/HipUtils.hpp>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/Task.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/UtilsOrigami.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include <Tensile/UtilsOrigami.hpp>
#include <array>
#include <iostream>
#include <optional>
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
#include <mxDataGenerator/PreSwizzle.hpp>
#endif
#include <origami/streamk.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <sstream>

#define TENSILELITE_TO_STR(x) #x
#define TENSILELITE_ENUMSTR(x) x, TENSILELITE_TO_STR(x)

#define HIP_VERSION_WITH_EXPERT_SCHEDULING_MODE 70353390

namespace TensileLite
{
    namespace
    {
        // OutputPeerD: the kernel adds this distance to every D store address to reach the peer
        // D. It is taken between the two buffers' batch 0, so it is the same whether the kernel
        // gets D as one pointer or as a batch pointer array (both D have the same layout).
        int64_t peerDDistance(ContractionInputs const& inputs)
        {
            return static_cast<int64_t>(reinterpret_cast<intptr_t>(inputs.peerD)
                                        - reinterpret_cast<intptr_t>(inputs.d));
        }

        size_t checkedAdd(size_t a, size_t b)
        {
            if(b > std::numeric_limits<size_t>::max() - a)
                throw std::runtime_error("Kernel launch size overflows size_t");
            return a + b;
        }

        // Twinned with KernelWriterAssembly.py a2aTailCopy.
        size_t a2aGemmTailWorkGroups(ContractionSolution::Problem const& problem)
        {
            const size_t rowBytes = problem.boundSize(0) / problem.world()
                                    * static_cast<size_t>(problem.b().elementBytes());
            const size_t rows = std::max<size_t>(1, FUSED_A2A_TAIL_COPY_BYTES / rowBytes);
            return CeilDivide(problem.freeSizeB(0), rows);
        }

        // A2AGemm staging-keep: the tail work-groups as whole rows of grid.x, a multiple of
        // clusterDim.y of them, after the tile rows.
        void addA2AGemmTailRows(dim3& grid, ContractionSolution::Problem const& problem, dim3 clusterDim)
        {
            if(problem.fusedA2A() != FusedA2A::A2AGemm || !problem.a2aStagingKeep() || grid.x == 0)
                return;
            const size_t rows = RoundUpToMultiple(
                CeilDivide(a2aGemmTailWorkGroups(problem), static_cast<size_t>(grid.x)),
                static_cast<size_t>(clusterDim.y));
            grid.y = checkedAdd(grid.y, rows);
        }

        size_t checkedMultiply(size_t a, size_t b)
        {
            if(b != 0 && a > std::numeric_limits<size_t>::max() / b)
                throw std::overflow_error("Spatial cluster product exceeds size_t");
            return a * b;
        }

        size_t divideUp(size_t a, size_t b)
        {
            if(b == 0)
                throw std::runtime_error("Spatial cluster has a zero tile dimension");
            return a / b + (a % b != 0);
        }

        void checkPersistentArgument(size_t value)
        {
            if(value > std::numeric_limits<uint32_t>::max())
                throw std::overflow_error("StreamK cluster schedule exceeds its 32-bit ABI");
        }

        // Batch stride for pre-swizzled gfx950 MX scales. The padding rule lives in
        // mxDataGenerator, which is an optional dependency (see tensilelite/CMakeLists.txt),
        // so fail loudly rather than silently substituting an unpadded stride that would
        // make the kernel read the wrong scale block.
        size_t preSwizzledScaleBatchStride([[maybe_unused]] TensorDescriptor const& t,
                                          [[maybe_unused]] char const*            semantic)
        {
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
            return DGen::preSwizzleScalesGFX950PaddedSize(t.sizes()[1], t.sizes()[0]);
#else
            throw std::runtime_error(concatenate(
                semantic,
                " requires mxDataGenerator; rebuild with HIPBLASLT_ENABLE_MXDATAGENERATOR=ON"));
#endif
        }
    }

    // A byte stride must fit the integer kernarg the kernel declares for it, because appendCustomType
    // truncates silently.
    static size_t checkedByteStride(size_t value, CustomArgType type, std::string const& name)
    {
        size_t limit = 0;
        switch(type)
        {
        case CustomArgType::int8:
            limit = std::numeric_limits<int8_t>::max();
            break;
        case CustomArgType::uint8:
            limit = std::numeric_limits<uint8_t>::max();
            break;
        case CustomArgType::int16:
            limit = std::numeric_limits<int16_t>::max();
            break;
        case CustomArgType::uint16:
            limit = std::numeric_limits<uint16_t>::max();
            break;
        case CustomArgType::int32:
            limit = std::numeric_limits<int32_t>::max();
            break;
        case CustomArgType::uint32:
            limit = std::numeric_limits<uint32_t>::max();
            break;
        case CustomArgType::int64:
            limit = std::numeric_limits<int64_t>::max();
            break;
        case CustomArgType::uint64:
            limit = std::numeric_limits<uint64_t>::max();
            break;
        default:
            throw std::runtime_error(concatenate(name, " needs an integer kernel argument"));
        }
        if(value > limit)
            throw std::runtime_error(
                concatenate(name, " ", value, " does not fit its kernel argument type"));
        return value;
    }

    enum class KERNELARGTYPE
    {
        NORMAL   = 0,
        HBM      = 1,
        USERARGS = 2
    };

    void setVariantToBuffer(ConstantVariant const& value,
                            void*                  buffer,
                            size_t                 bufferLength,
                            rocisa::DataType       type)
    {
        switch(type)
        {
        case rocisa::DataType::Float:
        {
            float* f_buffer = (float*)buffer;
            *f_buffer       = *std::get_if<float>(&value);
        }
        break;
        case rocisa::DataType::Double:
        {
            double* d_buffer = (double*)buffer;
            *d_buffer        = *std::get_if<double>(&value);
        }
        break;
        case rocisa::DataType::Half:
        {
            Half* fp16_buffer = (Half*)buffer;
            *fp16_buffer      = *std::get_if<Half>(&value);
        }
        break;
        case rocisa::DataType::Int32:
        {
            int32_t* i32_buffer = (int32_t*)buffer;
            *i32_buffer         = *std::get_if<int32_t>(&value);
        }
        break;
        case rocisa::DataType::BFloat16:
        {
            BFloat16* bf16_buffer = (BFloat16*)buffer;
            *bf16_buffer          = *std::get_if<BFloat16>(&value);
        }
        break;
        case rocisa::DataType::Int8:
        {
            int8_t* i8_buffer = (int8_t*)buffer;
            *i8_buffer        = *std::get_if<int8_t>(&value);
        }
        break;
        default:
        {
            if(bufferLength >= 16) // For complex
            {
                if(type == rocisa::DataType::ComplexFloat)
                {
                    std::complex<float>* c_buffer = (std::complex<float>*)buffer;
                    *c_buffer                     = *std::get_if<std::complex<float>>(&value);
                    return;
                }
                else if(type == rocisa::DataType::ComplexDouble)
                {
                    std::complex<double>* z_buffer = (std::complex<double>*)buffer;
                    *z_buffer                      = *std::get_if<std::complex<double>>(&value);
                    return;
                }
            }
            throw std::runtime_error("Unsupported ConstantVariant append type.");
        }
        }
    }

    class PrintBufferValueClass
    {
    public:
        explicit PrintBufferValueClass(void* buffer, size_t bufferLength, rocisa::DataType type)
            : m_buffer(buffer)
            , m_bufferLength(bufferLength)
            , m_type(type)
        {
        }

        friend std::ostream& operator<<(std::ostream& os, const PrintBufferValueClass& buf)
        {
            buf.printBufferValue(os);
            return os;
        }

    private:
        void printBufferValue(std::ostream& os) const
        {
            switch(m_type)
            {
            case rocisa::DataType::Float:
            {
                float* f_buffer = (float*)m_buffer;
                os << *f_buffer;
            }
            break;
            case rocisa::DataType::Double:
            {
                double* d_buffer = (double*)m_buffer;
                os << *d_buffer;
            }
            break;
            case rocisa::DataType::Half:
            {
                Half* fp16_buffer = (Half*)m_buffer;
                os << *fp16_buffer;
            }
            break;
            case rocisa::DataType::Int32:
            {
                int32_t* i32_buffer = (int32_t*)m_buffer;
                os << *i32_buffer;
            }
            break;
            case rocisa::DataType::BFloat16:
            {
                BFloat16* bf16_buffer = (BFloat16*)m_buffer;
                os << *bf16_buffer;
            }
            break;
            case rocisa::DataType::Int8:
            {
                int8_t* i8_buffer = (int8_t*)m_buffer;
                os << *i8_buffer;
            }
            break;
            default:
            {
                if(m_type == rocisa::DataType::ComplexFloat
                   && m_bufferLength >= sizeof(std::complex<float>))
                {
                    os << *(std::complex<float>*)m_buffer;
                    return;
                }
                if(m_type == rocisa::DataType::ComplexDouble
                   && m_bufferLength >= sizeof(std::complex<double>))
                {
                    os << *(std::complex<double>*)m_buffer;
                    return;
                }
                throw std::runtime_error("Unsupported ConstantVariant append type.");
            }
            }
        }
        void*            m_buffer;
        size_t           m_bufferLength;
        rocisa::DataType m_type;
    };

    template <typename TAct>
    void setDeviceUserArgs(std::vector<ContractionSolution::Problem> const& problems,
                           ContractionSolution::GroupedInputs const&        inputs,
                           DeviceUserArguments<TAct>*                       args)
    {
        for(auto const& problem : problems)
            if(problem.fusedA2A() == FusedA2A::A2AGemm)
                throw std::runtime_error("A2AGemm does not support device user arguments");

        for(int i = 0; i < problems.size(); i++)
        {
            const TensorDescriptor& e = problems[i].tensor(ContractionProblemGemm::TENSOR::E);
            const TensorDescriptor& d = problems[i].d();
            const TensorDescriptor& c = problems[i].c();
            const TensorDescriptor& b = problems[i].b();
            const TensorDescriptor& a = problems[i].a();

            size_t startStrideCD = 1; // FIXME: Magic number
            size_t startStrideAB = 1; // FIXME: Magic number

            auto& arg    = args[i];
            arg.m        = problems[i].problemSizes()[0];
            arg.n        = problems[i].problemSizes()[1];
            arg.batch    = problems[i].problemSizes()[2];
            arg.k        = problems[i].problemSizes()[3];
            arg.d        = const_cast<void*>(inputs.grouped[i].d);
            arg.c        = const_cast<void*>(inputs.grouped[i].c);
            arg.b        = const_cast<void*>(inputs.grouped[i].b);
            arg.a        = const_cast<void*>(inputs.grouped[i].a);
            arg.strideD1 = d.strides()[startStrideCD];
            arg.strideD2 = d.strides()[startStrideCD + 1];
            arg.strideC1 = c.strides()[startStrideCD];
            arg.strideC2 = c.strides()[startStrideCD + 1];
            arg.strideA1 = a.strides()[startStrideAB];
            arg.strideA2 = a.strides()[startStrideAB + 1];
            arg.strideB1 = b.strides()[startStrideAB];
            arg.strideB2 = b.strides()[startStrideAB + 1];
            setVariantToBuffer(
                inputs.grouped[i].alpha, arg.alpha, sizeof(arg.alpha), problems[i].alphaType());
            setVariantToBuffer(
                inputs.grouped[i].beta, arg.beta, sizeof(arg.beta), problems[i].betaType());
            arg.scaleA        = const_cast<void*>(inputs.grouped[i].scaleA);
            arg.scaleB        = const_cast<void*>(inputs.grouped[i].scaleB);
            arg.scaleC        = const_cast<void*>(inputs.grouped[i].scaleC);
            arg.scaleD        = const_cast<void*>(inputs.grouped[i].scaleD);
            arg.bias          = const_cast<void*>(inputs.grouped[i].bias);
            arg.scaleAlphaVec = const_cast<void*>(inputs.grouped[i].scaleAlphaVec);
            arg.e             = const_cast<void*>(inputs.grouped[i].e);
            arg.biasType      = (uint32_t)problems[i].bias().dataType();
            if(problems[i].useE())
            {
                arg.strideE1 = e.strides()[startStrideCD];
                arg.strideE2 = e.strides()[startStrideCD + 1];
            }
            else
            {
                arg.strideE1 = 0;
                arg.strideE2 = 0;
            }
            arg.act0           = (*std::get_if<TAct>(&inputs.grouped[i].activationArgs[0]));
            arg.act1           = (*std::get_if<TAct>(&inputs.grouped[i].activationArgs[1]));
            arg.activationType = (uint32_t)problems[i].getParams().activationEnum();
        }

        bool debug = Debug::Instance().printKernelArguments();
        if(debug)
        {
            std::cout << "Grouped gemm argsPtr kernels: " << std::endl;
            for(size_t i = 0; i < problems.size(); i++)
            {
                PrintBufferValueClass alphaPrint(
                    (void*)args[i].alpha, sizeof(args[i].alpha), problems[i].alphaType());
                PrintBufferValueClass betaPrint(
                    (void*)args[i].beta, sizeof(args[i].beta), problems[i].betaType());
                std::cout << "Gemm " << i << ":" << std::endl;
                std::cout << "   " << "m: " << args[i].m << std::endl;
                std::cout << "   " << "n: " << args[i].n << std::endl;
                std::cout << "   " << "batch: " << args[i].batch << std::endl;
                std::cout << "   " << "k: " << args[i].k << std::endl;
                std::cout << "   " << "D: " << args[i].d << std::endl;
                std::cout << "   " << "C: " << args[i].c << std::endl;
                std::cout << "   " << "A: " << args[i].a << std::endl;
                std::cout << "   " << "B: " << args[i].b << std::endl;
                std::cout << "   " << "strideD1: " << args[i].strideD1 << std::endl;
                std::cout << "   " << "strideD2: " << args[i].strideD2 << std::endl;
                std::cout << "   " << "strideC1: " << args[i].strideC1 << std::endl;
                std::cout << "   " << "strideC2: " << args[i].strideC2 << std::endl;
                std::cout << "   " << "strideA1: " << args[i].strideA1 << std::endl;
                std::cout << "   " << "strideA2: " << args[i].strideA2 << std::endl;
                std::cout << "   " << "strideB1: " << args[i].strideB1 << std::endl;
                std::cout << "   " << "strideB2: " << args[i].strideB2 << std::endl;
                std::cout << "   " << "Alpha: " << alphaPrint << std::endl;
                std::cout << "   " << "Beta: " << betaPrint << std::endl;
                std::cout << "   " << "scaleAlphaVec: " << args[i].scaleAlphaVec << std::endl;
                std::cout << "   " << "bias: " << args[i].bias << std::endl;
                std::cout << "   " << "e: " << args[i].e << std::endl;
                std::cout << "   " << "strideE1: " << args[i].strideE1 << std::endl;
                std::cout << "   " << "strideE2: " << args[i].strideE2 << std::endl;
                std::cout << "   " << "act0: " << args[i].act0 << std::endl;
                std::cout << "   " << "act1: " << args[i].act1 << std::endl;
                std::cout << "   " << "activationType: " << args[i].activationType << std::endl;
            }
        }
    }

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif
    template void
        setDeviceUserArgs<float>(std::vector<ContractionSolution::Problem> const& problems,
                                 ContractionSolution::GroupedInputs const&        inputs,
                                 DeviceUserArguments<float>*                      args);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

    PerfModel perf;

    static const std::map<ContractionSolution::MatchingTag, const char*>& MatchingTag2StringMap()
    {
        static const std::map<ContractionSolution::MatchingTag, const char*> MatchingTag2String
            = {{TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::Equal)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::GridBased)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::MeshBased)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::Range)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::FreeSize)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::Prediction)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::Experimental)},
               {TENSILELITE_ENUMSTR(ContractionSolution::MatchingTag::Others)}};
        return MatchingTag2String;
    }

    std::string ContractionSolution::matchingTag() const
    {
        return MatchingTag2StringMap().at(tag);
    }

    // check if this solution is a CU-Fallback solution for current hardware
    bool ContractionSolution::isFallbackForHW(Hardware const& hardware) const
    {
        using std::static_pointer_cast;

        // return the result if we already tested it.
        if(isFallbackCUSol != -1)
            return (isFallbackCUSol == 1);

        auto hw_pred
            = static_pointer_cast<Predicates::IsSubclass<Hardware, AMDGPU>>(hardwarePredicate);
        auto amdGPU = static_cast<AMDGPU const*>(&hardware);
        // if solution is from a standard cu lib, but current HW is not, then this is a Fallback sol.
        isFallbackCUSol
            = (hw_pred->value->type() == "Processor" && !(amdGPU->isStandardCU())) ? 1 : 0;

        return (isFallbackCUSol == 1);
    }

    std::vector<size_t> generatePackedIndicesA(ContractionSolution::Problem const& problem,
                                               size_t                              packBatchDims)
    {
        std::vector<size_t> packedIndices;

        // TODO -move packedIndices calc to problem decode.
        for(auto idx = 0; idx < problem.a().dimensions(); idx++)
        {
            bool isSum = problem.boundIndices().end()
                         != std::find_if(problem.boundIndices().begin(),
                                         problem.boundIndices().end(),
                                         [idx](const ContractionProblemGemm::BoundIndex& bi) {
                                             return bi.a == idx;
                                         });

            bool nonPackableBatch = false;
            // TODO - base this check on if the batch is SetConstStrideA=0 - if so,
            // don't pack
            if(!(packBatchDims & 0x1))
            {
                nonPackableBatch
                    = problem.batchIndices().end()
                      != std::find_if(problem.batchIndices().begin(),
                                      problem.batchIndices().end(),
                                      [idx](const ContractionProblemGemm::BatchIndex& bi) {
                                          return bi.a == idx;
                                      });
            }

            if(!isSum && !nonPackableBatch)
                packedIndices.push_back(idx);
        }

        return packedIndices;
    }

    std::vector<size_t> generatePackedIndicesB(ContractionSolution::Problem const& problem,
                                               size_t                              packBatchDims)
    {
        std::vector<size_t> packedIndices;

        // Pack in all non-summation indices, except don't need magic number for the
        // last one
        for(auto idx = 0; idx < problem.b().dimensions(); idx++)
        {
            bool isSum = problem.boundIndices().end()
                         != std::find_if(problem.boundIndices().begin(),
                                         problem.boundIndices().end(),
                                         [idx](const ContractionProblemGemm::BoundIndex& bi) {
                                             return bi.b == idx;
                                         });

            bool nonPackableBatch = false;
            // TODO - base this check on if the batch is SetConstStrideB=0 - if so,
            // don't pack
            if(!(packBatchDims & 0x2))
            {
                nonPackableBatch
                    = problem.batchIndices().end()
                      != std::find_if(problem.batchIndices().begin(),
                                      problem.batchIndices().end(),
                                      [idx](const ContractionProblemGemm::BatchIndex& bi) {
                                          return bi.b == idx;
                                      });
            }

            if(!isSum && !nonPackableBatch)
                packedIndices.push_back(idx);
        }

        return packedIndices;
    }

    namespace
    {
        template <typename KA>
        void appendLegacyDataParallelSchedulingArgs(ContractionSolution const& solution,
                                                   ContractionSolution::Problem const& problem,
                                                   KA& args,
                                                   uint32_t itersPerTile,
                                                   uint32_t grid)
        {
            // Prebuilt DP layout v0: six u32 slots, no workspace/flag pointer.
            // DataParallel argument layout v1 never uses these scheduling fields.
            // The flat space is in padded tiles here too, so that a solution with
            // a K unit keeps one convention across every path it can take.
            StreamK::Static::KernelArguments magicDivision;
            StreamK::Static::calculateMagicDivision(
                magicDivision,
                itersPerTile,
                solution.skKGranularity(),
                solution.internalArgsSupport.perTileExtraIters
                    && problem.getParams().uniformSummationOrder() != 0);
            args.template append<uint32_t>("itersPerTile", itersPerTile);
            args.template append<uint32_t>("magicNumberItersPerTile", magicDivision.magicNumber);
            args.template append<uint32_t>("magicShiftItersPerTile", magicDivision.magicShift);
            args.template append<uint32_t>("SKItersPerWG", 0);
            args.template append<uint32_t>("skGrid", grid);
            args.template append<uint32_t>("skTiles", 0);
        }

        // The decomposition the launch runs. Launches not built by
        // resolveStreamKSettings() (grouped GEMM) carry none.
        StreamK::Dynamic::KernelArguments
            launchDynamicSplit(ContractionSolution const&          solution,
                               PersistentLaunchSettings const&     launch,
                               ContractionSolution::Problem const& problem,
                               Hardware const&                     hardware)
        {
            return launch.dynamicSplit
                       ? *launch.dynamicSplit
                       : solution.streamKDynamicDecomposition(
                           problem, hardware, problem.getNumTiles(solution.sizeMapping, 1));
        }

        // Dynamic work-queue launches run tree reduction unless the
        // decomposition chose parallel (StreamK::Dynamic::KernelArguments::parallel).
        inline bool streamKDynamicParallel(PersistentLaunchSettings const& launch)
        {
            return launch.reduction == origami::reduction_t::parallel
                   && launch.effectiveWorkAssignment == StreamK::WorkAssignment::DynamicWorkQueue;
        }

        // Static parallel reduction passes Flags == nullptr, which is how its
        // kernels tell it from tree reduction; the dynamic path keeps the Flags
        // for its work queues and signals parallel reduction with a mode bit.
        inline bool streamKParallelWithoutFlags(PersistentLaunchSettings const& launch)
        {
            return launch.reduction == origami::reduction_t::parallel
                   && !streamKDynamicParallel(launch);
        }

        // Parts per tile of a parallel reduction, the gsu of its PostGSU kernel.
        inline size_t streamKParallelSplit(PersistentLaunchSettings const& launch, size_t tiles)
        {
            if(streamKDynamicParallel(launch))
            {
                TENSILE_ASSERT_EXC(launch.dynamicSplit.has_value());
                return launch.dynamicSplit->split;
            }
            return tiles > 0 ? launch.grid / tiles : 0;
        }

        template <typename KA>
        void appendActivationArgs(KA&                                 args,
                                  std::vector<ConstantVariant> const& values,
                                  rocisa::DataType                    type,
                                  int                                 count,
                                  bool                                packHalf)
        {
            const bool hasArgs = values.size() >= static_cast<size_t>(count);
            for(int i = 0; i < count; ++i)
            {
                const std::string name = "activation_" + std::to_string(i);
                if(type == rocisa::DataType::BFloat16)
                {
                    args.template append<float>(
                        name, hasArgs ? static_cast<float>(std::get<BFloat16>(values[i])) : 0.0f);
                    continue;
                }

                auto append = [&](std::string const& slot) {
                    if(hasArgs)
                        args.append(slot, values[i], type);
                    else
                        args.append(slot, 0.0f, type);
                };
                append(name);
                // Assembly expects pkf16; the HIP conversion kernel has scalar Half fields.
                if(packHalf && type == rocisa::DataType::Half)
                    append(name + "_hi");
            }
        }
    }

    template <bool T_Debug, bool insertKernelArgs, typename KA>
    void ContractionSolution::singleCallArgs(ContractionSolution::Problem const& problem,
                                             ContractionInputs const&            inputs,
                                             uint32_t const&        workspaceOffsetInByte,
                                             Hardware const*        hardware,
                                             dim3 const&            problemNumGroupTiles,
                                             dim3 const&            numWorkGroups,
                                             KA&                    args,
                                             PersistentLaunchSettings const& launch,
                                             size_t resolvedGlobalAccumulation) const
    {
        validatePersistentLoopArgsVersion();
        if(usesStreamKSpatialCluster())
        {
            if(!launch.clusterSchedule.enabled || launch.argsVersion != 2
               || (launch.reduction == origami::reduction_t::parallel
                   && (handwrittenCustomKernel() || problemType.sparse
                       || problemType.useGradient || sizeMapping.useSubtileImpl)))
                throw std::runtime_error("Invalid resolved StreamK cluster schedule");
            // In-kernel fixup and whole-block fallbacks require a flag buffer.
            if(launch.reduction == origami::reduction_t::tree && inputs.Synchronizer == nullptr)
                throw std::runtime_error("StreamK cluster multicast requires a non-null flag buffer");
            if(launch.workspaceBytes != 0 && inputs.ws == nullptr)
                throw std::runtime_error("StreamK cluster multicast requires its resolved partial workspace");
        }
        if(debugKernel)
        {
            args.template appendUnbound<unsigned int*>("debugBuffer");
        }

        TensorDescriptor const& a          = problem.a();
        TensorDescriptor const& mxsa       = problem.mxsa();
        TensorDescriptor const& b          = problem.b();
        TensorDescriptor const& mxsb       = problem.mxsb();
        TensorDescriptor const& c          = problem.c();
        TensorDescriptor const& d          = problem.d();
        TensorDescriptor const& e          = problem.tensor(ContractionProblemGemm::TENSOR::E);
        TensorDescriptor const& bias       = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
        TensorDescriptor const& compressed = problem.compressed();
        TensorDescriptor const& metadata   = problem.metadata();
        bool const pointerArrayBatch
            = problem.batchMode() == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY;

        uint32_t autoGsuVal = calculateAutoGSU(problem, hardware);
        uint32_t gsu = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal;

        {
            int idx = 0;
            for(auto size : problem.problemSizes())
            {
                args.template append<uint32_t>(concatenate_if<T_Debug>("size_", idx), size);
                idx++;
            }
        }

        if(internalArgsSupport.version < 3)
        {
            bool singleWSD = false;
            if(resolvedGlobalAccumulation == 1
               && (problemType.computeType != problemType.dType
                   || problemType.activationType != ActivationType::None))
                singleWSD = true;
            // Additional check for General Batched GEMM until GSU and StreamK are supported
            // in General Batched GEMM
            if(gsu > 1 && !sizeMapping.isStreamK()
               && ((singleWSD || resolvedGlobalAccumulation == 2)
                   || (resolvedGlobalAccumulation == 3)))
            {
                args.template append<void const*>("ws_d",
                                                  (uint8_t*)inputs.ws + workspaceOffsetInByte);
                if(resolvedGlobalAccumulation == 3)
                {
                    args.template append<void const*>("c", inputs.c);
                }
                else
                {
                    args.template append<void const*>("ws_c",
                                                      (uint8_t*)inputs.ws + workspaceOffsetInByte);
                }
            }
            else if(problemType.stridedBatched)
            {
                if(sizeMapping.isStreamK() && launch.reduction == origami::reduction_t::parallel)
                {
                    args.template append<void const*>("ws_d",
                                                      (uint8_t*)inputs.ws + workspaceOffsetInByte);
                    args.template append<void const*>("ws_c",
                                                      (uint8_t*)inputs.ws + workspaceOffsetInByte);
                }
                else
                {
                    args.template append<void const*>(
                        "d",
                        pointerArrayBatch && inputs.batchD
                            ? static_cast<void const*>(inputs.batchD)
                            : inputs.d);
                    args.template append<void const*>(
                        "c",
                        pointerArrayBatch && inputs.batchC
                            ? static_cast<void const*>(inputs.batchC)
                            : inputs.c);
                }
            }
            else
            {
                args.template append<void const* const*>("batchD", inputs.batchD);
                args.template append<void const* const*>("batchC", inputs.batchC);
            }
        }

        if(problemType.stridedBatched)
        {
            args.template append<void const*>(
                "a",
                pointerArrayBatch && inputs.batchA
                    ? static_cast<void const*>(inputs.batchA)
                    : problemType.sparse == 1 ? inputs.compressed : inputs.a);
            if(problemType.mxBlockA)
                args.template append<void const*>("mxsa", inputs.mxsa);
            args.template append<void const*>(
                "b",
                pointerArrayBatch && inputs.batchB
                    ? static_cast<void const*>(inputs.batchB)
                    : problemType.sparse == 2 ? inputs.compressed : inputs.b);
            if(problemType.mxBlockB)
                args.template append<void const*>("mxsb", inputs.mxsb);
        }
        else
        {
            args.template append<void const* const*>("batchA", inputs.batchA);
            args.template append<void const* const*>("batchB", inputs.batchB);
        }

        if(internalArgsSupport.version < 3)
        {
            if(problemType.sparse)
                args.template append<unsigned char const*>("metadata", inputs.metadata);

            // Additional check for General Batched GEMM until GSU and StreamK are supported
            // in General Batched GEMM
            //
            // Only non-atomic StreamK uses partial workspace and flags.
            // DataParallel writes final tiles without either pointer.
            if(sizeMapping.isStreamK() && sizeMapping.streamKAtomic == 0)
            {
                // Assert hardware is not null
                // For now grouped gemm is not supported and passes nullptr
                TENSILE_ASSERT_EXC(hardware != nullptr);

                // StreamK workspace + flags. Synchronizer has already been pointed
                // at the per-stream Stream-K region by the host for this solution,
                // which is what keeps two concurrent Stream-K kernels from clearing
                // each other's flags.
                args.template append<void const*>("ws", inputs.ws);
                if(streamKParallelWithoutFlags(launch))
                    args.template append<void*>("Flags", nullptr);
                else
                    args.template append<void*>("Flags", inputs.Synchronizer);
            }
        }

        size_t startStrideAB = problemType.useInitialStridesAB ? 0 : 1;
        size_t startStrideCD = problemType.useInitialStridesCD ? 0 : 1;

        if(internalArgsSupport.version < 3)
        {
            // Pass wsStride if it's not in MBSK mode
            bool gsuWSStride
                = gsu > 1 && resolvedGlobalAccumulation != 3 && !sizeMapping.isStreamK();
            bool skWSStride
                = sizeMapping.isStreamK() && launch.reduction == origami::reduction_t::parallel;
            // Additional check for General Batched GEMM until GSU and StreamK are supported
            // in General Batched GEMM
            if(gsuWSStride || skWSStride)
            {
                size_t wsStride = startStrideCD ? d.sizes()[0] : 1;
                for(size_t i = startStrideCD; i < d.dimensions(); i++)
                {
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideW_D", i),
                                                   wsStride);
                    wsStride *= d.sizes()[i];
                }

                wsStride = startStrideCD ? d.sizes()[0] : 1;
                for(size_t i = startStrideCD; i < c.dimensions(); i++)
                {
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideW_C", i),
                                                   wsStride);
                    wsStride *= d.sizes()[i];
                }
            }
            else
            {
                for(size_t i = startStrideCD; i < d.dimensions(); i++)
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideD", i),
                                                   d.strides()[i]);

                for(size_t i = startStrideCD; i < c.dimensions(); i++)
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideC", i),
                                                   c.strides()[i]);
            }
        }

        for(size_t i = startStrideAB; i < a.dimensions(); i++)
        {
            auto stride_a = problemType.sparse == 1 ? compressed.strides()[i] : a.strides()[i];
            args.template append<uint32_t>(concatenate_if<T_Debug>("strideA", i), stride_a);
        }

        if(problemType.mxBlockA)
            for(size_t i = startStrideAB; i < mxsa.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideMXSA", i), mxsa.strides()[i]);

        const size_t bStrideDivisor
            = problemType.fusedA2A == FusedA2A::A2AGemm ? problem.world() : 1;
        for(size_t i = startStrideAB; i < b.dimensions(); i++)
        {
            auto stride_b = problemType.sparse == 2 ? compressed.strides()[i] : b.strides()[i];
            args.template append<uint32_t>(concatenate_if<T_Debug>("strideB", i),
                                           stride_b / bStrideDivisor);
        }

        if(problemType.mxBlockB)
            for(size_t i = startStrideAB; i < mxsb.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideMXSB", i), mxsb.strides()[i]);

        if(problemType.sparse)
        {
            for(size_t i = startStrideAB; i < a.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideMetadata", i),
                                               metadata.strides()[i]);
        }

        if(internalArgsSupport.version >= 3)
        {
            if(problemType.sparse)
                args.template append<unsigned char const*>("metadata", inputs.metadata);

            // In outer version 3 only Flags stays here; StreamK's workspace
            // pointer is appended after alpha/beta. DataParallel has neither.
            if(sizeMapping.isStreamK() && sizeMapping.streamKAtomic == 0)
            {
                // Assert hardware is not null
                // For now grouped gemm is not supported and passes nullptr
                TENSILE_ASSERT_EXC(hardware != nullptr);

                if(streamKParallelWithoutFlags(launch))
                    args.template append<void*>("Flags", nullptr);
                else
                    args.template append<void*>("Flags", inputs.Synchronizer);
            }
        }

        if(internalArgsSupport.version < 3)
        {
            args.append("alpha", inputs.alpha, problem.alphaType());

            if(problem.alphaType() == rocisa::DataType::Half)
                args.append("alpha_2", inputs.alpha, problem.alphaType());

            if(problemType.useBeta)
            {
                args.append("beta", inputs.beta, problem.betaType());

                if(problem.betaType() == rocisa::DataType::Half)
                    args.append("beta_2", inputs.beta, problem.betaType());
            }

            if(sizeMapping.expertSchedulingMode > 0)
            {
                hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(hardware);
                if(hipAMDGPU
                   && (hipAMDGPU->processor == AMDGPU::Processor::gfx1200
                       || hipAMDGPU->processor == AMDGPU::Processor::gfx1201))
                {
                    int32_t esmRuntimeSupported = 0;
#if HIP_VERSION >= HIP_VERSION_WITH_EXPERT_SCHEDULING_MODE
                    HIP_CHECK_EXC(hipDeviceGetAttribute(&esmRuntimeSupported,
                                                        hipDeviceAttributeExpertSchedMode,
                                                        hipAMDGPU->deviceId));
#endif
                    args.template append<int32_t>("ESMRuntimeSupported", esmRuntimeSupported);
                }
            }
        }

        if(sizeMapping.isPersistentDataParallel())
        {
            const uint32_t itersPerTile = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));
            if(internalArgsSupport.persistentLoopArgsVersion == 1)
            {
                args.template append<uint32_t>("ItersPerTile", itersPerTile);
                args.template append<uint32_t>("PersistentGrid", launch.grid);
            }
            else
                appendLegacyDataParallelSchedulingArgs(*this, problem, args, itersPerTile, launch.grid);
        }
        else if(sizeMapping.isStreamK())
        {
            if(!sizeMapping.hasStaticAssignment() && !sizeMapping.hasDynamicAssignment() && !sizeMapping.hasHybridAssignment())
            {
                throw std::runtime_error("TileProcessingStrategy=StreamK requires "
                                         "WorkAssignment=StaticGrid, DynamicWorkQueue, or Hybrid");
            }

            if(gsu > 1)
            {
                std::cerr << "Warning: Stream-K Data Parallel does not support GSU > 1, "
                          << "setting GSU to 1." << std::endl;
                gsu = 1;
            }

            // Dynamic Stream-K uses a different kernel argument layout from Static StreamK.
            if(sizeMapping.hasDynamicAssignment())
            {
                assert(dynamic_cast<AMDGPU const*>(hardware) != nullptr);

                auto itersPerTile = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));
                // SKTiles, SKSplit and work items, debug overrides included.
                const auto dynamicStreamkItems = StreamK::Dynamic::calculateKernelArgs(
                    *hardware, launchDynamicSplit(*this, launch, problem, *hardware), launch.grid);

                args.template append<uint32_t>("ItersPerTile", itersPerTile);
                args.template append<uint32_t>("TotalItems", dynamicStreamkItems.totalItems);
                args.template append<uint32_t>("SKTiles", dynamicStreamkItems.tiles);
                args.template append<uint32_t>("SKSplit", dynamicStreamkItems.split);
                args.template append<uint32_t>("SKItersPerWI", dynamicStreamkItems.itersPerWI);
                args.template append<uint32_t>("SKGrid", dynamicStreamkItems.grid);
            }
            else if(sizeMapping.hasHybridAssignment())
            {
                // SK5 hybrid: pack 6 args for the active sub-mode (SK3/SK4 RegSet-alias
                // the same SGPR slots). Mode bit is bit 30 of slot 2 — not bit 31,
                // which magicNumberAlg2 uses as the magic-division "add" indicator.
                // Bit 29 of the same slot carries uniform summation order on the
                // static sub-path; see the wire-format note in the SK3 packer.

                AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(hardware);
                assert(pAMDGPU != nullptr && pAMDGPU->computeUnitCount != 0);

                auto sk3_tiles = problem.getNumTiles(sizeMapping, 1);
                auto sk3_itersPerTile
                    = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));

                const bool effectiveDynamic
                    = streamK5EffectiveDynamic(problem, *hardware);

                if(effectiveDynamic)
                {
                    const auto dynamicStreamkItems = StreamK::Dynamic::calculateKernelArgs(
                        *hardware, launchDynamicSplit(*this, launch, problem, *hardware), launch.grid);

                    // Slot 2 aliases MagicShiftItersPerTile (see Slot2Bits).
                    // skTiles must not collide with its top three bits. Free in
                    // practice: dynamicStreamkItems.tiles <= tiles and a 2^29
                    // tile count is unreachable.
                    TENSILE_ASSERT_EXC((dynamicStreamkItems.tiles
                                        & StreamK::Slot2Bits::TileReservedMask)
                                           == 0u
                                       && "Hybrid dynamic skTiles collides with mode/magic bits");
                    uint32_t packedSkTiles
                        = dynamicStreamkItems.tiles | StreamK::Slot2Bits::HybridModeBit;
                    if(dynamicStreamkItems.parallel)
                    {
                        // Only for kernels that honour the bit, every tile split
                        // and a launch sized for it (D/C are the workspace).
                        TENSILE_ASSERT_EXC(internalArgsSupport.dynamicParallel
                                           && dynamicStreamkItems.tiles == sk3_tiles
                                           && dynamicStreamkItems.split >= 2
                                           && launch.reduction == origami::reduction_t::parallel
                                           && "Hybrid dynamic parallel reduction not expressible");
                        packedSkTiles |= StreamK::Slot2Bits::DynamicParallelReductionBit;
                    }

                    args.template append<uint32_t>("ItersPerTile",
                                                   sk3_itersPerTile);
                    args.template append<uint32_t>("TotalItems",
                                                   dynamicStreamkItems.totalItems);
                    args.template append<uint32_t>("SKTiles|ModeBit",
                                                   packedSkTiles);
                    args.template append<uint32_t>("SKSplit", dynamicStreamkItems.split);
                    args.template append<uint32_t>("SKItersPerWI",
                                                   dynamicStreamkItems.itersPerWI);
                    args.template append<uint32_t>("SKGrid", dynamicStreamkItems.grid);
                }
                else
                {
                    // The Hybrid static sub-path mirrors standalone static arg packing.
                    // Bit 30 (Hybrid mode) stays clear.
                    const auto staticStreamkArgs = StreamK::Static::calculateKernelArgs(
                        sk3_tiles,
                        sk3_itersPerTile,
                        launch.grid,
                        launch.reduction,
                        pAMDGPU->skFullTiles,
                        internalArgsSupport.perTileExtraIters
                            && problem.getParams().uniformSummationOrder() != 0,
                        streamKUniformOrderDataParallel(
                            problem, *hardware, sk3_tiles, launch.grid, &effectiveDynamic),
                        skKGranularity());

                    args.template append<uint32_t>("ItersPerTile",
                                                   sk3_itersPerTile);
                    args.template append<uint32_t>("MagicNumberItersPerTile",
                                                   staticStreamkArgs.magicNumber);
                    args.template append<uint32_t>("MagicShiftItersPerTile",
                                                   staticStreamkArgs.magicShift);
                    args.template append<uint32_t>("SKItersPerWG",
                                                   staticStreamkArgs.itersPerWG);
                    args.template append<uint32_t>("skGrid", staticStreamkArgs.grid);
                    args.template append<uint32_t>("skTiles", staticStreamkArgs.skTiles);
                }
            }
            else
            {
                auto tiles = usesStreamKSpatialCluster()
                                 ? launch.clusterSchedule.blocks
                                 : problem.getNumTiles(sizeMapping, 1);

                // Clamp minimum iters per tile to 1 to allow stream-k index calculation to work in case K==0
                // In this case no actual iterations will be run, but workgroups will be mapped correctly for beta*C
                auto     itersPerTile = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));
                // The flat iteration space the device cuts counts tiles padded to
                // a whole K unit, so both its extent and the magic division that
                // maps a flat index back to a tile use the padded length. The
                // ItersPerTile argument below stays the real count: the kernel
                // compares StreamKLocalEnd against it to decide which workgroup
                // owns the tile's tail loop.
                AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(hardware);
                assert(launch.reduction == origami::reduction_t::parallel
                       || (pAMDGPU != nullptr && pAMDGPU->computeUnitCount != 0));

                // The uniform-summation-order bit is set iff the kernel has the
                // runtime gate AND the mode is on: without the capability term, a
                // solution whose assembly predates the gate (custom kernels, older
                // logic) would receive a bit it misreads.
                auto staticStreamkArgs = StreamK::Static::calculateKernelArgs(
                    tiles,
                    itersPerTile,
                    launch.grid,
                    launch.reduction,
                    pAMDGPU ? pAMDGPU->skFullTiles : 0,
                    StreamK::usePerTileSplit(*this, problem, launch, tiles, itersPerTile),
                    streamKUniformOrderDataParallel(
                        problem, *hardware, tiles, launch.grid, nullptr),
                    skKGranularity());
                // A spatial cluster launch supplies its own two-tile split.
                if(usesStreamKSpatialCluster()
                   && launch.reduction != origami::reduction_t::parallel)
                {
                    staticStreamkArgs.itersPerWG = launch.clusterSchedule.split.args.itersPerWG;
                    staticStreamkArgs.skTiles    = launch.clusterSchedule.split.args.skTiles;
                }

                args.template append<uint32_t>("itersPerTile", itersPerTile);
                args.template append<uint32_t>("magicNumberItersPerTile", staticStreamkArgs.magicNumber);
                args.template append<uint32_t>("magicShiftItersPerTile", staticStreamkArgs.magicShift);

                // Hand-written custom kernels still use totalIters; Tensile-generated
                // kernels follow the legacy non-custom layout.
                if(!customKernel.name.empty() && !customKernel.generated)
                {
                    args.template append<uint32_t>("totalIters", staticStreamkArgs.totalIters);
                }

                // Static StreamK uses the two-tile ABI.
                args.template append<uint32_t>("SKItersPerWG", staticStreamkArgs.itersPerWG);
                args.template append<uint32_t>("skGrid", staticStreamkArgs.grid);
                args.template append<uint32_t>("skTiles", staticStreamkArgs.skTiles);
            }
        }

        if(internalArgsSupport.version >= 3)
        {
            args.append("alpha", inputs.alpha, problem.alphaType());

            if(problem.alphaType() == rocisa::DataType::Half)
                args.append("alpha_2", inputs.alpha, problem.alphaType());

            // The beta slot is always emitted so the layout does not depend on UseBeta;
            // the kernel gates the beta math separately. Keep the "beta" name: append()
            // promotes small types to 32-bit only for names "alpha"/"beta", so a
            // differently named pad would be written at the wrong size.
            if(problemType.useBeta)
            {
                args.append("beta", inputs.beta, problem.betaType());

                if(problem.betaType() == rocisa::DataType::Half)
                    args.append("beta_2", inputs.beta, problem.betaType());
            }
            else
            {
                args.append("beta", 0.0f, problem.betaType());

                if(problem.betaType() == rocisa::DataType::Half)
                    args.append("beta_2", 0.0f, problem.betaType());
            }

            // ver3 places AddressWS after alpha/beta, see the StreamK block above.
            if(sizeMapping.isStreamK() && sizeMapping.streamKAtomic == 0)
            {
                args.template append<void const*>("ws", inputs.ws);
            }

            bool singleWSD = false;
            if(resolvedGlobalAccumulation == 1
               && (problemType.computeType != problemType.dType
                   || problemType.activationType != ActivationType::None))
                singleWSD = true;
            // Additional check for General Batched GEMM until GSU and StreamK are supported
            // in General Batched GEMM
            if(gsu > 1 && !sizeMapping.isStreamK()
               && ((singleWSD || resolvedGlobalAccumulation == 2)
                   || (resolvedGlobalAccumulation == 3)))
            {
                args.template append<void const*>("ws_d",
                                                  (uint8_t*)inputs.ws + workspaceOffsetInByte);
                if(resolvedGlobalAccumulation == 3)
                {
                    args.template append<void const*>("c", inputs.c);
                }
                else
                {
                    args.template append<void const*>("ws_c",
                                                      (uint8_t*)inputs.ws + workspaceOffsetInByte);
                }
            }
            else if(problemType.stridedBatched)
            {
                if(sizeMapping.isStreamK() && launch.reduction == origami::reduction_t::parallel)
                {
                    args.template append<void const*>("ws_d",
                                                      (uint8_t*)inputs.ws + workspaceOffsetInByte);
                    args.template append<void const*>("ws_c",
                                                      (uint8_t*)inputs.ws + workspaceOffsetInByte);
                }
                else
                {
                    args.template append<void const*>(
                        "d",
                        pointerArrayBatch && inputs.batchD
                            ? static_cast<void const*>(inputs.batchD)
                            : inputs.d);
                    args.template append<void const*>(
                        "c",
                        pointerArrayBatch && inputs.batchC
                            ? static_cast<void const*>(inputs.batchC)
                            : inputs.c);
                }
            }
            else
            {
                args.template append<void const* const*>("batchD", inputs.batchD);
                args.template append<void const* const*>("batchC", inputs.batchC);
            }

            // Pass wsStride if it's not in MBSK mode
            bool gsuWSStride
                = gsu > 1 && resolvedGlobalAccumulation != 3 && !sizeMapping.isStreamK();
            bool skWSStride
                = sizeMapping.isStreamK() && launch.reduction == origami::reduction_t::parallel;
            // Additional check for General Batched GEMM until GSU and StreamK are supported
            // in General Batched GEMM
            if(gsuWSStride || skWSStride)
            {
                size_t wsStride = startStrideCD ? d.sizes()[0] : 1;
                for(size_t i = startStrideCD; i < d.dimensions(); i++)
                {
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideW_D", i),
                                                   wsStride);
                    wsStride *= d.sizes()[i];
                }

                wsStride = startStrideCD ? d.sizes()[0] : 1;
                for(size_t i = startStrideCD; i < c.dimensions(); i++)
                {
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideW_C", i),
                                                   wsStride);
                    wsStride *= d.sizes()[i];
                }
            }
            else
            {
                for(size_t i = startStrideCD; i < d.dimensions(); i++)
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideD", i),
                                                   d.strides()[i]);

                for(size_t i = startStrideCD; i < c.dimensions(); i++)
                    args.template append<uint32_t>(concatenate_if<T_Debug>("strideC", i),
                                                   c.strides()[i]);
            }

            if(sizeMapping.expertSchedulingMode > 0)
            {
                hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(hardware);
                if(hipAMDGPU
                   && (hipAMDGPU->processor == AMDGPU::Processor::gfx1200
                       || hipAMDGPU->processor == AMDGPU::Processor::gfx1201))
                {
                    int32_t esmRuntimeSupported = 0;
#if HIP_VERSION >= HIP_VERSION_WITH_EXPERT_SCHEDULING_MODE
                    HIP_CHECK_EXC(hipDeviceGetAttribute(&esmRuntimeSupported,
                                                        hipDeviceAttributeExpertSchedMode,
                                                        hipAMDGPU->deviceId));
#endif
                    args.template append<int32_t>("ESMRuntimeSupported", esmRuntimeSupported);
                }
            }
        }

        if constexpr(insertKernelArgs)
            if(!internalArgsSupport.useUniversalArgs)
            {
                // generateSingleCall already packed these for the universal layout.
                auto [autoWGM, autoWGMXCC, autoWGMXCCCHUNK, autoWGMXCCSPLITK]
                    = calculateAutoWGM(problem, hardware, launch.grid);
                auto [autoStaggerUMapping, autoStaggerU, autoStaggerUStrideShift]
                    = calculateAutoStaggerU(problem, hardware, launch.grid, autoWGM);
                AdaptiveGemmNTAB ntab = calculateAdaptiveGemmNTAB(problem, hardware);
                kernelArgs<T_Debug, true>(0,
                                          (uint32_t)KERNELARGTYPE::NORMAL,
                                          args,
                                          0,
                                          hardware,
                                          problem.getParams(),
                                          autoWGM,
                                          autoWGMXCC,
                                          autoWGMXCCCHUNK,
                                          autoWGMXCCSPLITK,
                                          autoStaggerUMapping,
                                          autoStaggerU,
                                          autoStaggerUStrideShift,
                                          autoGsuVal,
                                          ntab);
            }

        // NOTE: an assumption here is A & B must be both MX data types or non-MX data types.
        //       Mixing is not supported.
        if(!problemType.useScaleAB.empty())
        {
            args.template append<void const*>("scaleA", inputs.scaleA);
            args.template append<void const*>("scaleB", inputs.scaleB);
        }
        if(problemType.useScaleCD) //kernel input data
        {
            args.template append<void const*>("scaleC", inputs.scaleC);
            args.template append<void const*>("scaleD", inputs.scaleD);
        }

        if(problemType.useScaleAlphaVec) //kernel input data
        {
            args.template append<void const*>("scaleAlphaVec", inputs.scaleAlphaVec);
        }

        bool runActivation = false;
        if((problemType.activationType != ActivationType::None) && sizeMapping.activationFused)
            runActivation = true;
        if(problemType.useBias)
        {
            // We save the bias data in ws_d
            if(problemType.useGradient && problem.biasSrc() == ContractionProblemGemm::TENSOR::D
               && inputs.bias != nullptr)
                args.template append<void const*>("ws_bias",
                                                  (uint8_t*)inputs.ws + workspaceOffsetInByte);
            else
            {
                if(problemType.stridedBatched)
                {
                    args.template append<void const*>("bias", inputs.bias);
                }
                else
                {
                    args.template append<void const* const*>("batchBias", inputs.batchBias);
                }
            }

            if(!problemType.useGradient
               || (problemType.useGradient
                   && (problem.biasSrc() == ContractionProblemGemm::TENSOR::A
                       || problem.biasSrc() == ContractionProblemGemm::TENSOR::B)))
            {
                args.template append<uint32_t>("bias_type",
                                               static_cast<uint32_t>(problem.bias().dataType()));
                if(problemType.useBias)
                {
                    args.template append<uint32_t>(
                        "strideBias",
                        static_cast<uint32_t>(problem.useBias() && bias.dimensions()
                                                  ? bias.strides()[bias.dimensions() - 1]
                                                  : 0)); // reserved
                }
            }
        }

        if(problemType.useGateResidual)
        {
            if(problemType.stridedBatched)
                args.template append<void const*>("gateResidual", inputs.gateResidual);
            else
                args.template append<void const* const*>("batchGateResidual",
                                                         inputs.batchGateResidual);
            bool hasGate = problem.useGateResidual();
            args.template append<uint32_t>(
                "gate_type",
                static_cast<uint32_t>(
                    hasGate ? problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL).dataType()
                            : problemType.gateResidualDataTypeWhiteList.at(0)));

            TensorDescriptor const& gate
                = problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL);
            for(size_t i = startStrideCD; i < d.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideGate", i),
                                               hasGate ? gate.strides()[i] : 0);
        }

        if(scaleAlphaVectorMode(problemType.useScaleAlphaVec) == 3 || problemType.useBias == 3)
        {
            args.template append<uint32_t>("factorDim",
                                           static_cast<uint32_t>(problem.getParams().factorDim()));
        }

        if(problemType.useE)
        {
            args.template append<void*>("e", inputs.e);
            for(size_t i = startStrideCD; i < e.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideE", i),
                                               e.strides()[i]);
        }

        if(runActivation)
        {
            appendActivationArgs(args,
                                 inputs.activationArgs,
                                 problemType.activationComputeDataType,
                                 problemType.activationArgLength,
                                 /*packHalf=*/true);
            if(problemType.activationType == ActivationType::All
               || problemType.activationType == ActivationType::Hipblaslt_all)
            {
                args.template append<uint32_t>(
                    "activationType", static_cast<uint32_t>(problem.getParams().activationEnum()));
            }
        }

        // After the activation arguments and before the amax ones, as in the kernel signature.
        if(problemType.outputPeerD)
            args.template append<int64_t>("DeltaPeerD", peerDDistance(inputs));

        if(problemType.outputAmaxD)
        {
            args.template append<const void*>("AddrAmaxOut", inputs.amaxD);
            args.template append<const void*>("AmaxWS",
                                              (uint8_t*)inputs.ws + workspaceOffsetInByte);
            args.template append<const void*>("AmaxSync", inputs.Synchronizer);
        }
    }

    inline uint32_t getNumWorkGroups(const KernelInvocation& rv)
    {
        return rv.numWorkItems.x / rv.workGroupSize.x / rv.workGroupSize.y / rv.workGroupSize.z;
    }

    inline uint32_t getNumWorkGroups(ContractionSolution::Problem const& problem,
                                     const SizeMapping&                  sizeMapping)
    {
        size_t numWorkGroupsX = 1;
        size_t numWorkGroupsY = 1;
        size_t numWorkGroupsZ = 1;

        for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
        {
            numWorkGroupsX *= problem.freeSizeA(i);
        }
        for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
        {
            numWorkGroupsY *= problem.freeSizeB(i);
        }

        for(size_t i = 0; i < problem.batchIndices().size(); i++)
        {
            if(sizeMapping.packBatchDims & 0x1)
                numWorkGroupsX *= problem.batchSize(i);
            if(sizeMapping.packBatchDims & 0x2)
                numWorkGroupsY *= problem.batchSize(i);
            if(!sizeMapping.packBatchDims)
                numWorkGroupsZ *= problem.batchSize(i);
        }

        if(problem.transposeC01())
            std::swap(numWorkGroupsX, numWorkGroupsY);

        numWorkGroupsX = CeilDivide(numWorkGroupsX, sizeMapping.macroTile.x);
        numWorkGroupsY = CeilDivide(numWorkGroupsY, sizeMapping.macroTile.y);

        return numWorkGroupsX * numWorkGroupsY * numWorkGroupsZ;
    }

    std::tuple<int32_t, size_t, size_t, size_t> ContractionSolution::calculateAutoWGM(
        Problem const& problem, Hardware const* hardware, uint32_t const skgrid) const
    {
        if(usesStreamKSpatialCluster())
            return std::make_tuple(1, size_t{1}, size_t{0}, size_t{0});
        // Hardware
        AMDGPU const*         pAMDGPU   = dynamic_cast<AMDGPU const*>(hardware);
        hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(hardware);

        // Default WGM
        int32_t  defaultWGM          = 1;
        uint32_t defaultWGMXCC       = 1;
        uint32_t defaultWGMXCCCHUNK  = 0;
        uint32_t defaultWGMXCCSPLITK = 0;

        // Dynamically pick the values
        if(sizeMapping.isPersistent() && skgrid != 0 && sizeMapping.workGroupMapping == 0
           && sizeMapping.workGroupMappingXCC == -1)
        {
            auto sizes = problem.problemSizes();
            // Try to find cached WGM, WGMXCC, WGMXCCCHUNK, WGMXCCSPLITK
            auto cachedWGMParams = wgmParamsCache.find(problem);

            if(cachedWGMParams == std::make_tuple(INT32_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX))
            {
                if(sizes.size() >= 4)
                {
                    // Built as PredictionLibrary builds the ranking's problem, so both see
                    // the same operand layouts and pick the same WGM.
                    auto miDataType = datatypeToAnalyticalDatatype(problem.computeInputTypeA());
                    if(problem.f32XdlMathOp() == rocisa::DataType::XFloat32)
                        miDataType = origami::data_type_t::XFloat32;
                    origami::problem_t origami_problem = {
                        .size        = {sizes[0], sizes[1], sizes[3]},
                        .batch       = sizes[2],
                        // CU budget hint; 0 = use all CUs.
                        .num_cus     = static_cast<size_t>(problem.getParams().smCountTarget()),
                        .a_transpose = problem.transA() ? origami::transpose_t::T
                                                        : origami::transpose_t::N,
                        .b_transpose = problem.transB() ? origami::transpose_t::T
                                                        : origami::transpose_t::N,
                        .a_dtype     = datatypeToAnalyticalDatatype(problem.a().dataType()),
                        .b_dtype     = datatypeToAnalyticalDatatype(problem.b().dataType()),
                        .c_dtype     = datatypeToAnalyticalDatatype(problem.c().dataType()),
                        .d_dtype     = datatypeToAnalyticalDatatype(problem.d().dataType()),
                        .mi_dtype    = miDataType,
                    };
                    setOrigamiMXBlockSizes(origami_problem, problem);
                    // Origami ranks an auto mapping with this same call.
                    origami::config_t origami_config = {
                        .mt            = {static_cast<size_t>(sizeMapping.macroTile.x),
                                          static_cast<size_t>(sizeMapping.macroTile.y),
                                          static_cast<size_t>(sizeMapping.depthU)},
                        .cache_hints_a = sizeMapping.cacheHintA(),
                        .cache_hints_b = sizeMapping.cacheHintB(),
                    };

                    origami::workgroup_mapping_t prediction_results
                        = origami::select_workgroup_mapping(origami_problem,
                                                            *(hipAMDGPU->analyticalHardware),
                                                            origami_config,
                                                            skgrid);

                    defaultWGM          = prediction_results.wgm;
                    defaultWGMXCC       = prediction_results.wgmxcc;
                    defaultWGMXCCCHUNK  = prediction_results.wgmxccchunk;
                    defaultWGMXCCSPLITK = prediction_results.wgmxccsplitk;

                    // Add to cache only if dynamically calculated.
                    wgmParamsCache.add(
                        std::make_tuple(defaultWGM, defaultWGMXCC, defaultWGMXCCCHUNK, defaultWGMXCCSPLITK),
                        problem);
                    if(Debug::Instance().printPropertyEvaluation())
                        std::cout << "AutoWGM - WGM: " << defaultWGM
                                  << ", WGMXCC: " << defaultWGMXCC
                                  << ", WGMXCCCHUNK: " << defaultWGMXCCCHUNK
                                  << ", WGMXCCSPLITK: " << defaultWGMXCCSPLITK << std::endl;
                }
            }
            else
            {
                std::tie(defaultWGM, defaultWGMXCC, defaultWGMXCCCHUNK, defaultWGMXCCSPLITK)
                    = cachedWGMParams;
            }
        }
        else
        {
            // Default WGM
            if(sizeMapping.workGroupMapping == 0)
            {
                auto numCU  = hipAMDGPU->analyticalHardware->N_CU;
                auto numXCD = hipAMDGPU->analyticalHardware->NUM_XCD;

                defaultWGM = std::ceil(std::sqrt(numCU / numXCD));
            }
            else
                defaultWGM = sizeMapping.workGroupMapping;

            // Default WGMXCC
            if(sizeMapping.workGroupMappingXCC == -1)
                defaultWGMXCC = hipAMDGPU->analyticalHardware->NUM_XCD;
            else
                defaultWGMXCC = sizeMapping.workGroupMappingXCC;

            // Default WGMXCCCHUNK
            defaultWGMXCCCHUNK  = 0;

            // Default WGMXCCSPLITK
            defaultWGMXCCSPLITK = 0;
        }

        // If values are explicitly specified at runtime, they override predictions and default values
        if(pAMDGPU->fixedWGM != std::numeric_limits<int>::max())
            defaultWGM = pAMDGPU->fixedWGM;
        if(pAMDGPU->fixedWGMXCC != std::numeric_limits<size_t>::max())
            defaultWGMXCC = pAMDGPU->fixedWGMXCC;
        if(pAMDGPU->fixedWGMXCCCHUNK != std::numeric_limits<size_t>::max())
            defaultWGMXCCCHUNK = pAMDGPU->fixedWGMXCCCHUNK;
        if(pAMDGPU->fixedWGMXCCSPLITK != std::numeric_limits<size_t>::max())
            defaultWGMXCCSPLITK = pAMDGPU->fixedWGMXCCSPLITK;

        // These range assertions only apply when SpaceFillingCurve (SFC) is not used.
        // When SFC is enabled, workGroupMapping contains a packed 32-bit encoding of
        // grid dimensions (SFCWGM) which can exceed the normal WGM range.
        if(!internalArgsSupport.useSFC)
        {
            if(sizeMapping.workGroupMappingXCC == -1)
            {
                // New bit layout: 10 K + 8 chunk + 4 XCC + 10 WGM
                assert(std::fabs(defaultWGM) < 512);   // 10-bit signed
                assert(defaultWGMXCC < 16);             // 4 bits
                assert(defaultWGMXCCCHUNK < 256);       // 8 bits
                assert(defaultWGMXCCSPLITK < 1024);     // 10 bits
            }
            else
            {
                // Old bit layout (used when WorkGroupMappingXCC != -1)
                assert(std::fabs(defaultWGM) < 1024);
                assert(defaultWGMXCC >= 0 && defaultWGMXCC < 64);
                assert(defaultWGMXCCCHUNK >= 0 && defaultWGMXCCCHUNK < 1024);
            }
        }

        return std::make_tuple(defaultWGM, defaultWGMXCC, defaultWGMXCCCHUNK, defaultWGMXCCSPLITK);
    }

    std::tuple<size_t, size_t, size_t> ContractionSolution::calculateAutoStaggerU(
        Problem const& problem, Hardware const* hardware, uint32_t skgrid, int32_t autoWGM) const
    {
        // Uniform order disables the entire stagger group regardless of WGM. Return
        // before runtime overrides and never put these zeros in the prediction cache.
        if(problem.getParams().uniformSummationOrder() != 0 || usesStreamKSpatialCluster())
            return std::make_tuple(size_t{0}, size_t{0}, size_t{0});
        // Hardware
        AMDGPU const*         pAMDGPU   = dynamic_cast<AMDGPU const*>(hardware);
        hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(hardware);

        // Default StaggerU
        size_t defaultStaggerUMapping     = 0;
        size_t defaultStaggerU            = 0;
        size_t defaultStaggerUStrideShift = 0;

        // Dynamically pick the values
        if(sizeMapping.isPersistent() && skgrid != 0 && sizeMapping.workGroupMapping == 0
           && sizeMapping.workGroupMappingXCC == -1)
        {
            auto sizes = problem.problemSizes();
            // Try to find cached StaggerUMapping, StaggerU and StaggerUStrideShift
            auto cachedStaggerUParams = staggerUParamsCache.find(problem);

            if(cachedStaggerUParams == std::make_tuple(SIZE_MAX, SIZE_MAX, SIZE_MAX))
            {
                if(sizes.size() >= 4)
                {
                    origami::problem_t origami_problem = {
                        .size    = {sizes[0], sizes[1], sizes[3]},
                        .batch   = sizes[2],
                        // CU budget hint; 0 = use all CUs.
                        .num_cus = static_cast<size_t>(problem.getParams().smCountTarget()),
                        .a_dtype = datatypeToAnalyticalDatatype(problem.a().dataType()),
                        .b_dtype = datatypeToAnalyticalDatatype(problem.b().dataType()),
                    };
                    origami::config_t origami_config = {
                        .mt            = {static_cast<size_t>(sizeMapping.macroTile.x),
                                          static_cast<size_t>(sizeMapping.macroTile.y),
                                          static_cast<size_t>(sizeMapping.depthU)},
                        .cache_hints_a = sizeMapping.cacheHintA(),
                        .cache_hints_b = sizeMapping.cacheHintB(),
                    };

                    origami::staggerU_t prediction_results
                        = origami::select_staggerU(origami_problem,
                                                   *(hipAMDGPU->analyticalHardware),
                                                   origami_config,
                                                   skgrid,
                                                   autoWGM);

                    defaultStaggerUMapping     = prediction_results.staggerUMapping;
                    defaultStaggerU            = prediction_results.staggerU;
                    defaultStaggerUStrideShift = prediction_results.staggerUStrideShift;

                    // Add to cache only if dynamically calculated.
                    staggerUParamsCache.add(std::make_tuple(defaultStaggerUMapping,
                                                            defaultStaggerU,
                                                            defaultStaggerUStrideShift),
                                            problem);
                    if(Debug::Instance().printPropertyEvaluation())
                        std::cout << "AutoStaggerU - Mapping: " << defaultStaggerUMapping
                                  << ", StaggerU: " << defaultStaggerU
                                  << ", StaggerUStrideShift: " << defaultStaggerUStrideShift
                                  << std::endl;
                }
            }
            else
            {
                std::tie(defaultStaggerUMapping, defaultStaggerU, defaultStaggerUStrideShift)
                    = cachedStaggerUParams;
            }
        }
        else
        {
            defaultStaggerUMapping     = sizeMapping.staggerUMapping;
            defaultStaggerU            = sizeMapping.staggerU;
            defaultStaggerUStrideShift = sizeMapping.staggerStrideShift;
        }

        // If values are explicitly specified at runtime, they override predictions and default values
        if(pAMDGPU->fixedStaggerUMapping != std::numeric_limits<size_t>::max())
            defaultStaggerUMapping = pAMDGPU->fixedStaggerUMapping;
        if(pAMDGPU->fixedStaggerU != std::numeric_limits<size_t>::max())
            defaultStaggerU = pAMDGPU->fixedStaggerU;
        if(pAMDGPU->fixedStaggerUStrideShift != std::numeric_limits<size_t>::max())
            defaultStaggerUStrideShift = pAMDGPU->fixedStaggerUStrideShift;

        // Mapping should be in this range: [0, 1, 2, 3, 4]
        assert(defaultStaggerUMapping < 5);
        // StaggerU should be power of 2 and less than 65: [0, 2, 4, 8, 16, 32, 64]
        assert((defaultStaggerU & (defaultStaggerU - 1)) == 0 && defaultStaggerU < 65);
        // StaggerUStrideShift is packed in 5-bit field (bits [12:8]), valid range [0, 31]
        assert(defaultStaggerUStrideShift <= 31);

        return std::make_tuple(defaultStaggerUMapping, defaultStaggerU, defaultStaggerUStrideShift);
    }

    std::tuple<size_t, size_t, size_t> ContractionSolution::calculateGroupedAutoStaggerU(
        std::vector<Problem> const& problems, Hardware const* hardware, int32_t autoWGM) const
    {
        const auto uso = std::find_if(problems.begin(), problems.end(), [](Problem const& p) {
            return p.getParams().uniformSummationOrder() != 0;
        });
        return calculateAutoStaggerU(
            uso != problems.end() ? *uso : problems[0], hardware, 0, autoWGM);
    }

    uint32_t ContractionSolution::calculateAutoGSU(Problem const&  problem,
                                                   Hardware const* hardware) const
    {
        // if original GSU is not -1
        if(sizeMapping.globalSplitU != -1)
        {
            // std::cout<<"Returning the sizeMapping.globalsplitU value as autoGSU: "<<sizeMapping.globalSplitU<<"\n";
            return sizeMapping.globalSplitU;
        }

        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(hardware);
        assert(pAMDGPU);
        uint32_t numCUs = pAMDGPU->computeUnitCount;
        uint32_t numWGs = getNumWorkGroups(problem, sizeMapping);
        // avoid zero division
        if(numWGs == 0)
        {
            return 1;
        }
        uint32_t MT0       = sizeMapping.macroTile.x;
        uint32_t MT1       = sizeMapping.macroTile.y;
        uint32_t MT2       = sizeMapping.depthU;
        uint32_t M         = problem.freeSizeA(0);
        uint32_t N         = problem.freeSizeB(0);
        uint32_t B         = problem.batchSize(0);
        uint32_t K         = problem.boundSize(0);
        uint32_t GSULimit1 = std::max(1u, (uint32_t)std::floor(numCUs / numWGs));
        uint32_t GSULimit2 = std::max(1u, (uint32_t)std::floor((float)K / (float)MT2 / 3.0));
        uint32_t gsuVal    = std::min(GSULimit2, std::max(1u, GSULimit1));

        // WorkgroupNumberCheck
#define MAX_WORKGROUP_NUMBER 16777216
        if(gsuVal > 1)
            gsuVal = std::min(gsuVal,
                         static_cast<uint32_t>(MAX_WORKGROUP_NUMBER / std::ceil(static_cast<float>(M) / MT0)
                             / std::ceil(static_cast<float>(N) / MT1) / B));

        // GlobalSplitUCheckMinK
        if(gsuVal > 1)
            gsuVal = std::min(gsuVal, static_cast<uint32_t>(std::ceil(static_cast<float>(K) / MT2)));

        // SynchronizerSizeCheck
        //
        // MBSK owns the GSU region: a grouped GEMM is bounded by the one slot at
        // its problem index and by the slot count, a non-grouped one by the whole
        // buffer (see GsuSynchronizerElements). Bounding usage is what keeps a
        // solution from running past the end of its region.
        if(gsuVal > 1 && sizeMapping.globalAccumulation == 3) // MBSK
        {
            uint32_t synchronizerUsage
                = sizeMapping.synchronizerSizePerWG * problem.getNumTiles(sizeMapping, 1) * B;

            bool fits = problem.groupedGemm()
                            ? (synchronizerUsage <= GsuSynchronizerElements
                               && problem.groupedGemmCount() <= SynchronizerGroupedSlots)
                            : (synchronizerUsage
                               <= GsuSynchronizerElements * SynchronizerGroupedSlots);

            gsuVal = fits ? gsuVal : 1;
        }

        // Avoid selecting a gsu value that would make launch grid over the limit
        uint32_t tiles0        = CeilDivide(M, MT0);
        uint32_t tiles1        = CeilDivide(N, MT1);
        uint32_t tiles         = tiles0 * tiles1 * B;
        uint32_t workGroupSize = sizeMapping.workGroupSize.x * sizeMapping.workGroupSize.y
                                 * sizeMapping.workGroupSize.z;
        uint32_t maxGsuValue = (std::numeric_limits<uint32_t>::max() / workGroupSize) / tiles;
        gsuVal               = std::min(gsuVal, maxGsuValue);

        // avoid gsu < 1
        gsuVal = std::max(gsuVal, 1u);

        static const char* envStr = std::getenv("TENSILE_AUTO_GSU_ALGO");
        if(envStr != NULL)
            std::cout << "autoGSU is calculated: " << gsuVal << std::endl;

        return gsuVal;
    }

    ContractionSolution::AdaptiveGemmNTAB
        ContractionSolution::calculateAdaptiveGemmNTAB(Problem const&  problem,
                                                      Hardware const* hardware) const
    {
        // Hardware is currently unused: the heuristic below is purely
        // shape/alignment/iter-count based and has been validated.
        // Kept in the signature so a future ISA-specific fallback (e.g. a
        // different L1 policy on a new arch) can plug in without touching
        // every call site.
        (void)hardware;

        AdaptiveGemmNTAB result{};
        if(sizeMapping.adaptiveGemmNTAB == 0)
            return result;

        const uint32_t MT0    = sizeMapping.macroTile.x;                    // MT_M
        const uint32_t MT1    = sizeMapping.macroTile.y;                    // MT_N
        const uint32_t depthU = static_cast<uint32_t>(sizeMapping.depthU);  // MT_K

        const uint32_t bpeA    = static_cast<uint32_t>(problem.a().elementBytes());
        const uint32_t bpeB    = static_cast<uint32_t>(problem.b().elementBytes());
        const uint32_t minLenA = 128 / bpeA; // elements that fit one 128 B cache line
        const uint32_t minLenB = 128 / bpeB;

        const uint32_t ldA = problem.a().strides()[1];
        const uint32_t ldB = problem.b().strides()[1];

        const uint32_t M = problem.freeSizeA(0);
        const uint32_t N = problem.freeSizeB(0);
        const uint32_t K = problem.boundSize(0);

        // Stride-1 (contiguous) macro-tile dim per transpose. A and B are
        // both col-major tensors, so stride-1 is whichever index is the
        // leading one in the Tensile tensor name:
        //   transA()==false  (Ailk): stride-1 = i (=M) -> contigA = MT_M (=MT0)
        //   transA()==true   (Alik): stride-1 = l (=K) -> contigA = MT_K (=depthU)
        //   transB()==false  (Bljk): stride-1 = l (=K) -> contigB = MT_K (=depthU)
        //   transB()==true   (Bjlk): stride-1 = j (=N) -> contigB = MT_N (=MT1)
        // Note the A/B asymmetry: Tensile's transA()==true shifts A's contig
        // from M to K, but transB()==true shifts B's contig from K to N.
        const bool     transA  = problem.transA();
        const bool     transB  = problem.transB();
        const uint32_t contigA = transA ? depthU : MT0;
        const uint32_t contigB = transB ? MT1    : depthU;

        // Shape gate. NT=4 (cache bypass) is only profitable when the OTHER
        // dim fits in one macro-tile: then the dominant tensor has no
        // cross-WG reuse in L1 (every WG streams its slab once), so bypassing
        // L1 is pure win and frees L1 for the short side. Dense (non-skinny)
        // GEMMs still reuse each line across WGs; skip NT=4 there.
        const bool skinnyA = (N <= MT1);
        const bool skinnyB = (M <= MT0);
        const bool longA   = (static_cast<uint64_t>(M) >= static_cast<uint64_t>(MT0) * 256);
        const bool longB   = (static_cast<uint64_t>(N) >= static_cast<uint64_t>(MT1) * 128);

        // Alignment gate. NT=4 has to consume whole 128 B cache lines;
        // otherwise each straddling load pulls two lines from HBM and the
        // bypass savings evaporate. Both the contiguous macro-tile dim AND
        // the leading stride must be cache-line multiples.
        const bool alignedA = (contigA % minLenA == 0) && (ldA % minLenA == 0);
        const bool alignedB = (contigB % minLenB == 0) && (ldB % minLenB == 0);

        // Main-loop iteration floor. The NTA/NTB kernArg bits only drive the
        // main unroll body; PGR prefetches and the tail loop run under the
        // static NonTemporalA/B kernel parameter. loopIters > 2 guarantees
        // at least one main-body iter under PGR=2 so the bypass actually
        // executes; at or below 2 iters everything lives in PGR/tail and the
        // runtime choice is a no-op (pure overhead).
        const uint32_t loopIters = (depthU > 0) ? (K / depthU) : 0;
        const bool     enough    = loopIters > 2;

        // These constraints are intentionally conservative: keep the gate off
        // small problems where bypassing L1 has no streaming benefit.
        if(skinnyA && longA && alignedA && enough)
            result.nta = 4;
        if(skinnyB && longB && alignedB && enough)
            result.ntb = 4;

        static const char* envStr = std::getenv("TENSILE_ADAPTIVE_GEMM_NTAB_ALGO");
        if(envStr != nullptr)
        {
            std::cout << "AdaptiveGemmNTAB: nta=" << result.nta << " ntb=" << result.ntb
                      << " (M=" << M << " N=" << N << " K=" << K
                      << " MT0=" << MT0 << " MT1=" << MT1 << " DU=" << depthU
                      << " transA=" << transA << " transB=" << transB
                      << " contigA=" << contigA << " contigB=" << contigB
                      << " minLenA=" << minLenA << " minLenB=" << minLenB
                      << " ldA=" << ldA << " ldB=" << ldB
                      << " loopIters=" << loopIters
                      << " longA=" << longA << " longB=" << longB << ")"
                      << "\n";
        }

        return result;
    }

    template <bool T_Debug>
    void ContractionSolution::calculateInternalArgs(uint32_t&                           internalArg0,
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
                                                    AdaptiveGemmNTAB                    ntab) const
    {
        uint32_t       gsu                 = param.gsu() > 0 ? param.gsu() : autoGsuVal;
        bool           gsuc                = false; // initialized false
        bool           gsuwgmrr            = false; // initialized false
        int32_t        wgm                 = param.wgm() != 0 ? param.wgm() : autoWGM;
        size_t         wgmxcc              = param.wgmxcc() != 0 ? param.wgmxcc() : autoWGMXCC;
        size_t         wgmxccchunk         = autoWGMXCCCHUNK;
        size_t         wgmxccsplitk        = autoWGMXCCSPLITK;
        int32_t        wgmxccg             = -1; // initialized -1
        size_t         staggerUMapping     = autoStaggerUMapping;
        size_t         staggerU            = autoStaggerU;
        size_t         staggerUStrideShift = autoStaggerUStrideShift;
        const uint32_t mask16              = 0xFFFF;
        const uint32_t mask14              = 0x3FFF;
        const uint32_t mask8               = 0xFF;

        if(problemType.fusedA2A == FusedA2A::A2AGemm && (wgm < 0 || wgmxcc > 1))
            throw std::runtime_error("[fused-a2a] A2AGemm requires WorkGroupMapping >= 0 and "
                                     "WorkGroupMappingXCC = 1; got "
                                     + std::to_string(wgm) + " and " + std::to_string(wgmxcc)
                                     + ".");
        if(problemType.fusedA2A == FusedA2A::GemmRS && (wgm != 1 || wgmxcc > 1))
            throw std::runtime_error("[fused-a2a] GemmRS requires WorkGroupMapping = 1 and "
                                     "WorkGroupMappingXCC = 1; got "
                                     + std::to_string(wgm) + " and " + std::to_string(wgmxcc)
                                     + ".");

        internalArg0 = 0;
        internalArg1 = 0;

        // GSU bit-width depends on InternalArgsSupport.version and alpha support:
        //   v <  3: GSU occupies bits 0..13 (mask 0x3FFF, max 16383)
        //   v >= 3: GSU narrowed to bits 0..11 (mask 0x0FFF, max 4095);
        //           bits 12/13 carry NTA / NTB for AdaptiveGemmNTAB.
        //   deviceScalarAlpha capability: GSU narrowed to bits 0..10
        //           (mask 0x07FF, max 2047); bit 11 selects scalar alpha.
        constexpr uint32_t kGsuMaskV3               = 0x0FFF;
        constexpr uint32_t kGsuMaskDeviceScalar     = 0x07FF;
        constexpr uint32_t kDeviceScalarAlphaBitPos = 11;
        constexpr uint32_t kNtaBitPos               = 12;
        constexpr uint32_t kNtbBitPos               = 13;
        const bool         useNtabBits              = (internalArgsSupport.version >= 3);
        const bool         scalarAlphaSupport
            = scaleAlphaSupportsDeviceScalar(problemType.useScaleAlphaVec);
        const uint32_t     gsuMask                  = scalarAlphaSupport
                                                          ? kGsuMaskDeviceScalar
                                                          : (useNtabBits ? kGsuMaskV3 : mask14);
        if(param.deviceScalarAlpha() && !scalarAlphaSupport)
        {
            throw std::runtime_error(
                "Device scalar alpha requires UseScaleAlphaVec scalar support (5/6/7).");
        }
        // Belt-and-suspenders: if a v<3 solution somehow has AGNTAB!=0, that's a codegen bug.
        assert((useNtabBits || sizeMapping.adaptiveGemmNTAB == 0)
               && "AdaptiveGemmNTAB requires InternalArgsSupport.version >= 3");
        // Only forward NT bits if both the kernel knows the new layout AND the
        // solution actually opted in to AdaptiveGemmNTAB. Otherwise leave bits clear
        // so a v<3 kernel reading 0x3FFF doesn't see them folded into GSU.
        const uint32_t ntaBit = (useNtabBits && sizeMapping.adaptiveGemmNTAB != 0
                                 && ntab.nta == 4)
                                    ? 1
                                    : 0;
        const uint32_t ntbBit = (useNtabBits && sizeMapping.adaptiveGemmNTAB != 0
                                 && ntab.ntb == 4)
                                    ? 1
                                    : 0;
        const uint32_t deviceScalarAlphaBit = param.deviceScalarAlpha() ? 1 : 0;

        if(internalArgsSupport.wgm && internalArgsSupport.version == 0)
        {
            if(wgm > 255)
                wgm = 255;
            if(gsu > 255)
                gsu = 255;
            uint32_t wgShift8 = (mask8 & (uint32_t)wgm) << 8;
            internalArg0      = internalArg0 | wgShift8;
        }

        if(internalArgsSupport.wgm && internalArgsSupport.version >= 1)
        {
            if(internalArgsSupport.version == 1)
            {
                internalArg1 = wgm;
            }
            else if(internalArgsSupport.version >= 2 && !internalArgsSupport.useSFC)
            {
                // NB: get value from param= set in runtime / vs value from sizeMapping: from logic yaml.
                //     param: default values: [xcc = 0, xccg = 0]. So when we never set xcc/xccg in runtime: we always get from sizeMapping.
                //     From sizeMapping = from logic yaml. If not set in Config-Yaml, use default value [1, -1]
                wgmxccg
                    = param.wgmxccg() != 0 ? param.wgmxccg() : sizeMapping.workGroupMappingXCCGroup;
                if(wgmxcc >= 1 && wgmxccg == -1)
                {
                    AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(hardware);
                    assert(pAMDGPU != nullptr && pAMDGPU->computeUnitCount != 0);
                    wgmxccg = pAMDGPU->computeUnitCount;
                }
                // if using WGMXCCn1, wgmxccg is not used. Repurpose it for wgmxccchunk
                if(sizeMapping.workGroupMappingXCC == -1)
                {
                    // New bit layout: K(31:22) | chunk(21:14) | xcc(13:10) | wgm(9:0)
                    internalArg1 = internalArg1
                                   | ((wgmxccsplitk & 0x3FF) << 22)
                                   | ((wgmxccchunk & 0xFF) << 14)
                                   | ((wgmxcc & 0xF) << 10)
                                   | (wgm & 0x3FF);
                }
                else
                {
                    // Old bit layout: wgmxccg(31:22) | wgmxcc(21:16) | wgm(15:0)
                    internalArg1 = internalArg1 | (wgmxccg << 22) | (wgmxcc << 16) | (mask16 & wgm);
                }

                // Cluster kernels skip WGMXCC, so ClusterAIDRemap reads the partition's XCC
                // count from bits 21:16 and its AID count from bits 31:22 instead; any AID
                // count but 2 (0 = unknown) makes it skip the AID split.
                if(sizeMapping.clusterDim.x * sizeMapping.clusterDim.y > 1
                   && (!sizeMapping.isPersistent() || sizeMapping.hasStaticAssignment()))
                {
                    uint32_t    numXCC    = 0;
                    uint32_t    numAID    = 0;
                    auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(hardware);
                    if(hipAMDGPU && hipAMDGPU->analyticalHardware
                       && hipAMDGPU->analyticalHardware->is_cdna5())
                    {
                        numXCC = hipAMDGPU->analyticalHardware->NUM_XCD;
                        numAID = hipAMDGPU->analyticalHardware->num_l2_domains();
                    }
                    if(numXCC > 0x3F || numAID > 0x3FF)
                        numXCC = numAID = 0;
                    const uint32_t wgmMask
                        = sizeMapping.workGroupMappingXCC == -1 ? 0x3FFu : mask16;
                    internalArg1 = (internalArg1 & wgmMask) | (numAID << 22) | (numXCC << 16);
                }
            }
            else if(internalArgsSupport.version >= 2 && internalArgsSupport.useSFC)
            {
                internalArg1 = wgm;
            }
        }

        // support gsuc and gsuwgmrr after version 2
        if(internalArgsSupport.version >= 2)
        {
            gsuc     = param.gsuc() > 0 ? param.gsuc() : sizeMapping.globalSplitUCoalesced;
            gsuwgmrr = param.gsuwgmrr() > 0 ? param.gsuwgmrr()
                                            : sizeMapping.globalSplitUWorkGroupMappingRoundRobin;
        }

        // Runtime sanity: GSU must fit in the solution's advertised layout.
        if(((uint32_t)gsu & ~gsuMask) != 0)
        {
            std::stringstream gsuMaskHex;
            gsuMaskHex << "0x" << std::hex << gsuMask;
            std::string msg
                = std::string("GSU value ") + std::to_string((uint32_t)gsu)
                  + " exceeds the GSU bit-field in internalArg0 (max allowed="
                  + std::to_string(gsuMask) + ", gsuMask=" + gsuMaskHex.str()
                  + ", InternalArgsSupport.version=" + std::to_string(internalArgsSupport.version)
                  + ", AdaptiveGemmNTAB=" + std::to_string(sizeMapping.adaptiveGemmNTAB)
                  + ", deviceScalarAlphaSupport="
                  + std::to_string(scalarAlphaSupport)
                  + "). Bits 12/13 may carry NTA/NTB, and device-scalar-alpha-capable"
                  + " kernels reserve bit 11 for scalar/vector selection.";
            throw std::runtime_error(msg.c_str());
        }
        internalArg0 = internalArg0 | ((uint32_t)gsuc << 15) | ((uint32_t)gsuwgmrr << 14)
                       | (ntbBit << kNtbBitPos) | (ntaBit << kNtaBitPos)
                       | (deviceScalarAlphaBit << kDeviceScalarAlphaBitPos)
                       | (gsuMask & (uint32_t)gsu);

        // StaggerU
        if(internalArgsSupport.staggerU)
        {
            constexpr size_t staggerMask1 = 0x1F00;
            // Mapping owns the 3-bit field [15:13]. The range assert in
            // calculateAutoStaggerU() compiles out under NDEBUG, so mask it or
            // an out-of-range value spills into neighbouring bits.
            size_t           sum          = (staggerUMapping & 0x7) << 13;
            size_t           sus          = staggerMask1 & (staggerUStrideShift << 8);
            size_t           su           = kInternalArg0StaggerUMask & staggerU;
            if(Debug::Instance().disableStaggerU())
                su = 0;
            su           = su | sus;
            su           = su | sum;
            internalArg0 = internalArg0 | (su << kInternalArg0StaggerUShift);
        }
        else if(T_Debug && Debug::Instance().disableStaggerU())
            std::cout << "solution doesn't support configurable staggerU" << std::endl;
    }

    bool ContractionSolution::pureGemmCall(Problem const& problem, ContractionInputs const& inputs) const
    {
        if(!internalArgsSupport.pureGemmArgBit || problemType.groupedGemm)
            return false;
        // Features the pure-gemm pass has no copy of (the capability excludes them already).
        if(problemType.useGradient || problemType.useE || problemType.useGateResidual
           || problemType.useScaleCD || !problemType.useScaleAB.empty() || problemType.outputAmaxD
           || problemType.outputPeerD || problem.getParams().deviceScalarAlpha())
            return false;
        if(problemType.useBeta)
        {
            // The kernel tests the bits of the beta kernarg, so -0.0 is not pure.
            KernelArguments beta(false);
            beta.append("beta", inputs.beta, problem.betaType());
            auto const* bytes = static_cast<uint8_t const*>(beta.data());
            for(size_t i = 0; i < beta.size(); i++)
                if(bytes[i] != 0)
                    return false;
        }
        if(problemType.useBias
           && (problemType.stridedBatched ? inputs.bias : static_cast<void const*>(inputs.batchBias))
                  != nullptr)
            return false;
        if(problemType.useScaleAlphaVec && inputs.scaleAlphaVec != nullptr)
            return false;
        if(problemType.activationType != ActivationType::None
           && problem.getParams().activationEnum() != ActivationType::None)
            return false;
        return true;
    }

    template <bool T_Debug, bool Legacy, typename KA>
    void ContractionSolution::kernelArgs(uint32_t                            gemmCount,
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
                                         AdaptiveGemmNTAB                    ntab) const
    {
        if constexpr(!Legacy)
        {
            gemmCount = gemmCount & 0x3FFFFFFF;
            // Currently 0 for kernel args, 1 for args located in HBM. This is a temporary slot.
            gemmCount = gemmCount | (argType << 30);
            args.template append<uint32_t>("gemm_count", gemmCount);
        }

        uint32_t internalArg0;
        uint32_t internalArg1;
        calculateInternalArgs<T_Debug>(internalArg0, internalArg1, hardware, param, autoWGM, autoWGMXCC, autoWGMXCCCHUNK, autoWGMXCCSPLITK, autoStaggerUMapping, autoStaggerU, autoStaggerUStrideShift, autoGsuVal, ntab);

        args.template append<uint32_t>("internalArgs", internalArg0);

        if(internalArgsSupport.version >= 1)
        {
            args.template append<int32_t>("internalArgs1", internalArg1);
            args.template append<uint32_t>("numWorkGroups", numWorkGroups);
        }
    }

    void ContractionSolution::calculateTiles(dim3& tiles,
                                             ContractionSolution::Problem const& problem) const
    {
        tiles.x = 1;
        tiles.y = 1;

        for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
        {
            tiles.x *= problem.freeSizeA(i);
        }
        for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
        {
            tiles.y *= problem.freeSizeB(i);
        }

        tiles.z = 1;
        for(size_t i = 0; i < problem.batchIndices().size(); i++)
        {
            // if(sizeMapping.packBatchDims & 0x1)
            //     numWorkGroups.x *= problem.batchSize(i);
            // if(sizeMapping.packBatchDims & 0x2)
            //     numWorkGroups.y *= problem.batchSize(i);
            if(!sizeMapping.packBatchDims)
                tiles.z *= problem.batchSize(i);
        }

        if(problem.transposeC01())
            std::swap(tiles.x, tiles.y);

        tiles.x = CeilDivide(tiles.x, customKernel.macrotile.x);
        tiles.y = CeilDivide(tiles.y, customKernel.macrotile.y);
    }

    size_t ContractionSolution::customTilesK(ContractionSolution::Problem const& problem) const
    {
        // std::invalid_argument, so WorkspaceCheck drops the solution instead of
        // failing the whole query.
        if(customKernel.macrotile.z == 0)
            throw std::invalid_argument(concatenate(
                "Custom kernel ", customKernel.name, " splits K but has no macrotile depth"));
        size_t k = 1;
        for(size_t i = 0; i < problem.boundIndices().size(); i++)
            k *= problem.boundSize(i);
        return CeilDivide<size_t>(k, customKernel.macrotile.z);
    }

    void ContractionSolution::calculateGrid(dim3&                               workGroupSize,
                                            dim3&                               numWorkGroups,
                                            ContractionSolution::Problem const& problem) const
    {
        workGroupSize.x = checkedMultiply(checkedMultiply(sizeMapping.workGroupSize.x,
                                                         sizeMapping.workGroupSize.y),
                                          sizeMapping.workGroupSize.z);
        workGroupSize.y = 1;
        workGroupSize.z = 1;

        numWorkGroups.x = 1;
        numWorkGroups.y = 1;

        for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
        {
            numWorkGroups.x = checkedMultiply(numWorkGroups.x, problem.freeSizeA(i));
        }
        for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
        {
            numWorkGroups.y = checkedMultiply(numWorkGroups.y, problem.freeSizeB(i));
        }

        numWorkGroups.z = 1;
        for(size_t i = 0; i < problem.batchIndices().size(); i++)
        {
            if(sizeMapping.packBatchDims & 0x1)
                numWorkGroups.x = checkedMultiply(numWorkGroups.x, problem.batchSize(i));
            if(sizeMapping.packBatchDims & 0x2)
                numWorkGroups.y = checkedMultiply(numWorkGroups.y, problem.batchSize(i));
            if(!sizeMapping.packBatchDims)
                numWorkGroups.z = checkedMultiply(numWorkGroups.z, problem.batchSize(i));
        }

        if(problem.transposeC01())
            std::swap(numWorkGroups.x, numWorkGroups.y);

        if(usesStreamKSpatialCluster())
        {
            checkPersistentArgument(numWorkGroups.x);
            checkPersistentArgument(numWorkGroups.y);
            checkPersistentArgument(numWorkGroups.z);
        }
        numWorkGroups.x = divideUp(numWorkGroups.x, sizeMapping.macroTile.x);
        numWorkGroups.y = divideUp(numWorkGroups.y, sizeMapping.macroTile.y);
    }

    dim3 ContractionSolution::clusterLaunchGrid(Problem const&  problem,
                                                Hardware const& hardware) const
    {
        // Mirrors the non-persistent cluster branch of generateSingleCall.
        dim3 workGroupSize, grid;
        calculateGrid(workGroupSize, grid, problem);

        uint32_t gsu = problem.getParams().gsu() > 0 ? problem.getParams().gsu()
                                                     : calculateAutoGSU(problem, &hardware);
        if(gsu > 0)
            grid.y = checkedMultiply(grid.y, static_cast<size_t>(gsu));

        grid.x = RoundUpToMultiple(grid.x, sizeMapping.clusterDim.x);
        grid.y = RoundUpToMultiple(grid.y, sizeMapping.clusterDim.y);
        addA2AGemmTailRows(grid, problem, sizeMapping.clusterDim);
        return grid;
    }

    bool ContractionSolution::clusterLaunchGridFits(Problem const&  problem,
                                                    Hardware const& hardware) const
    {
        bool enableCluster = (sizeMapping.clusterDim.x > 1 || sizeMapping.clusterDim.y > 1);
        if(!enableCluster || sizeMapping.isPersistent())
            return true;

        // The limit counts clusters. grid.y is already a whole number of
        // clusters, and clusterDim.z is 1, so grid.z is the cluster count in z.
        dim3 grid = clusterLaunchGrid(problem, hardware);
        return divideUp(grid.y, sizeMapping.clusterDim.y) <= KernelInvocation::MaxClusterGridDimYZ
               && grid.z <= KernelInvocation::MaxClusterGridDimYZ;
    }

    namespace
    {
        struct SpatialClusterGeometry
        {
            dim3 tiles, blocks;
            size_t totalTiles, totalBlocks, clusterSize;
        };

        SpatialClusterGeometry spatialClusterGeometry(ContractionSolution const& solution,
                                                       ContractionProblemGemm const& problem)
        {
            dim3 workGroupSize, tiles;
            solution.calculateGrid(workGroupSize, tiles, problem);
            const auto& c = solution.sizeMapping.clusterDim;
            const dim3 blocks{divideUp(tiles.x, c.x), divideUp(tiles.y, c.y), tiles.z};
            return {tiles, blocks,
                    checkedMultiply(checkedMultiply(tiles.x, tiles.y), tiles.z),
                    checkedMultiply(checkedMultiply(blocks.x, blocks.y), blocks.z),
                    checkedMultiply(c.x, c.y)};
        }

        // The caller converts its scheduling grid to logical clusters first:
        // DataParallel stores physical peers; StreamK ABI2 stores clusters.
        dim3 spatialClusterLaunch(size_t clusters, dim3 const& clusterDim)
        {
            return {checkedMultiply(clusters, clusterDim.x), clusterDim.y, 1};
        }
    }

    // Temporary: restored from develop. Builds the kernarg buffer via the
    // hand-written per-feature path (singleCallArgs) rather than the generic
    // CustomKernel.args iteration in generateCustomCall. Used for all
    // Tensile-generated kernels (see gating in solve()) so their launch
    // arguments are byte-identical to develop while generateCustomCall is
    // validated for newer features.
    template <bool T_Debug>
    KernelInvocation
        ContractionSolution::generateSingleCall(ContractionSolution::Problem const& problem,
                                                ContractionInputs const&            inputs,
                                                Hardware const&                     hardware,
                                                PersistentLaunchSettings const&              launch,
                                                GSUSettings const&                  gsuSettings) const
    {
        KernelInvocation rv;

        rv.isSingleCall = true;

        rv.args = KernelArguments(T_Debug);

        rv.args.reserve(1024, 128);

        rv.kernelName = kernelName;

        calculateGrid(rv.workGroupSize, rv.numWorkGroups, problem);

        dim3 problemNumGroupTiles = rv.numWorkGroups;

        uint32_t autoGsuVal = calculateAutoGSU(problem, &hardware);
        uint32_t gsu = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal;
        if(gsu > 0)
            rv.numWorkGroups.y *= gsu;

        if(sizeMapping.isPersistent())
        {
            if(usesStreamKSpatialCluster()
               || (sizeMapping.isPersistentDataParallel()
                   && (sizeMapping.clusterDim.x > 1 || sizeMapping.clusterDim.y > 1)))
            {
                if(usesStreamKSpatialCluster() && !launch.clusterSchedule.enabled)
                    throw std::runtime_error("Missing resolved StreamK cluster schedule");
                const size_t clusters = usesStreamKSpatialCluster() ? launch.grid
                    : launch.grid / checkedMultiply(sizeMapping.clusterDim.x, sizeMapping.clusterDim.y);
                rv.numWorkGroups = spatialClusterLaunch(clusters, sizeMapping.clusterDim);
            }
            else
            {
                // Linear persistent launch outside the spatial DP cluster path.
                rv.numWorkGroups.x = launch.grid;
                rv.numWorkGroups.y = 1;
                rv.numWorkGroups.z = 1;
                // A whole-tile StreamK fallback keeps grid == totalTiles so it
                // needs no partial workspace. Extra physical workgroups hit the
                // static kernel's no-work exit; do not change its logical grid.
                if(sizeMapping.isStreamK() && sizeMapping.hasStaticAssignment()
                   && sizeMapping.clusterDim.x > 1 && sizeMapping.clusterDim.y == 1
                   && launch.grid == launch.totalTiles)
                    rv.numWorkGroups.x = RoundUpToMultiple(rv.numWorkGroups.x,
                                                           sizeMapping.clusterDim.x);
            }
        }

        bool enableCluster = (sizeMapping.clusterDim.x > 1 || sizeMapping.clusterDim.y > 1);
        if(problemType.fusedA2A == FusedA2A::A2AGemm && problem.a2aStagingKeep()
           && (sizeMapping.isPersistent() || rv.numWorkGroups.z != 1
               || (enableCluster ? gsu > 1 || problem.transposeC01()
                                 : internalArgsSupport.version < 1)))
            throw std::runtime_error("[fused-a2a] A2AGemm staging-keep requires a linear tile grid");
        if(!enableCluster)
        {
            addA2AGemmTailRows(rv.numWorkGroups, problem, sizeMapping.clusterDim);
            if(internalArgsSupport.version >= 1)
            {
                rv.numWorkGroups.x *= (rv.numWorkGroups.y * rv.numWorkGroups.z);
                rv.numWorkGroups.y = 1;
                rv.numWorkGroups.z = 1;
            }
        }

        rv.clusterDim = sizeMapping.clusterDim;

        // The HIP driver rejects a cluster launch whose grid is not divisible by
        // clusterDim, so round the tile-space grid of a non-persistent kernel up.
        // Its padded work-groups early-exit before the cluster barrier and the
        // surviving peers' broadcast masks are trimmed to the present lanes
        // (computeMulticastMaskReduction). The DataParallel cluster grid above is
        // already a whole number of clusters. StreamK selects aligned workers;
        // only its whole-tile fallback can pad the physical launch above.
        if(enableCluster && !sizeMapping.isPersistent())
        {
            rv.numWorkGroups.x = RoundUpToMultiple(rv.numWorkGroups.x, rv.clusterDim.x);
            rv.numWorkGroups.y = RoundUpToMultiple(rv.numWorkGroups.y, rv.clusterDim.y);
            addA2AGemmTailRows(rv.numWorkGroups, problem, rv.clusterDim);
        }

        rv.numWorkItems.x = rv.workGroupSize.x * rv.numWorkGroups.x;
        rv.numWorkItems.y = rv.workGroupSize.y * rv.numWorkGroups.y;
        rv.numWorkItems.z = rv.workGroupSize.z * rv.numWorkGroups.z;

        rv.sharedMemBytes = 0;

        if(internalArgsSupport.useUniversalArgs)
        {
            auto [autoWGM, autoWGMXCC, autoWGMXCCCHUNK, autoWGMXCCSPLITK]
                = calculateAutoWGM(problem, &hardware, launch.grid);
            auto [autoStaggerUMapping, autoStaggerU, autoStaggerUStrideShift]
                = calculateAutoStaggerU(problem, &hardware, launch.grid, autoWGM);
            if constexpr(T_Debug)
            {
                std::cout << "OCCUPANCY: " << sizeMapping.CUOccupancy << std::endl;
                std::cout << "WGM: " << autoWGM << ", WGMXCC: " << autoWGMXCC
                          << ", WGMXCCCHUNK: " << autoWGMXCCCHUNK
                          << ", WGMXCCSPLITK: " << autoWGMXCCSPLITK << std::endl;
                std::cout << "StaggerUMapping: " << autoStaggerUMapping
                          << ", StaggerU: " << autoStaggerU
                          << ", StaggerUStrideShift: " << autoStaggerUStrideShift << std::endl;
            }
            AdaptiveGemmNTAB ntab = calculateAdaptiveGemmNTAB(problem, &hardware);
            uint32_t const   gemmCount = 1 | (pureGemmCall(problem, inputs) ? PureGemmArgBit : 0);
            if(T_Debug)
                std::cout << "PureGemmArgBit: " << ((gemmCount & PureGemmArgBit) ? 1 : 0)
                          << " (capability " << internalArgsSupport.pureGemmArgBit << ")"
                          << std::endl;
            if(problem.batchMode() == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY)
            {
                kernelArgs<T_Debug, false>( gemmCount,
                                            3,
                                            rv.args,
                                            usesStreamKSpatialCluster()
                                                ? launch.clusterSchedule.physicalGrid
                                                : getNumWorkGroups(rv),
                                            &hardware,
                                            problem.getParams(),
                                            autoWGM,
                                            autoWGMXCC,
                                            autoWGMXCCCHUNK,
                                            autoWGMXCCSPLITK,
                                            autoStaggerUMapping,
                                            autoStaggerU,
                                            autoStaggerUStrideShift,
                                            autoGsuVal,
                                            ntab);
            }
            else
            {
                kernelArgs<T_Debug, false>( gemmCount,
                                            0,
                                            rv.args,
                                            usesStreamKSpatialCluster()
                                                ? launch.clusterSchedule.physicalGrid
                                                : getNumWorkGroups(rv),
                                            &hardware,
                                            problem.getParams(),
                                            autoWGM,
                                            autoWGMXCC,
                                            autoWGMXCCCHUNK,
                                            autoWGMXCCSPLITK,
                                            autoStaggerUMapping,
                                            autoStaggerU,
                                            autoStaggerUStrideShift,
                                            autoGsuVal,
                                            ntab);
            }
        }
        singleCallArgs<T_Debug, true>(problem,
                                      inputs,
                                      0,
                                      &hardware,
                                      problemNumGroupTiles,
                                      rv.numWorkGroups,
                                      rv.args,
                                      launch,
                                      gsuSettings.globalAccumulation);

        if(gsuSettings.globalAccumulation == 3 || sizeMapping.adaptiveGemmGSUA == 1) // MBSK or MB with AdaptiveGemmGSUA
        {
            rv.args.append<void const*>("dstD", inputs.d);
            // MBSK: synchronizer address, MB: null address
            rv.args.append<void const*>("Synchronizer",
                                        gsuSettings.globalAccumulation == 3
                                        ? inputs.Synchronizer
                                        : NULL);
            rv.args.append<uint32_t>("GSUSync", 0);
        }

        // Batch offset support for General Batched GEMM (SupportUserArgs kernels).
        // Appended at the tail, after the dstD/Synchronizer block, to match the
        // kernel signature order (see Signature.py).
        if(!problemType.groupedGemm && (customKernel.name.empty() || customKernel.generated))
        {
            rv.args.append<int64_t>("batchOffsetD", inputs.batchOffsetD);
            rv.args.append<int64_t>("batchOffsetC", inputs.batchOffsetC);
            rv.args.append<int64_t>("batchOffsetA", inputs.batchOffsetA);
            rv.args.append<int64_t>("batchOffsetB", inputs.batchOffsetB);
        }

        // The fused GEMM+A2A segment follows batchOffsets in the kernel signature.
        if(problemType.fusedA2A != FusedA2A::Disabled)
        {
            checkFusedA2ABufAligned(
                problemType.fusedA2A, inputs.fusedA2APeers, inputs.fusedA2AMyRank);
            checkFusedA2AGsu(problemType.fusedA2A, gsu);
            AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
            appendFusedSegment(rv.args,
                               inputs.fusedA2APeers,
                               inputs.fusedA2ACounter,
                               inputs.fusedA2AMyRank,
                               problem.world(),
                               inputs.fusedA2ADrain,
                               static_cast<uint32_t>(problem.fusedA2AExtent()),
                               static_cast<uint32_t>(pAMDGPU ? pAMDGPU->computeUnitCount : 0));
        }

        // CU-occupancy probe tail args (layout: Signature.py addOccupancyProbeArgs).
        // A grid smaller than minGrid is padded with probe-only WGs so the probe
        // covers minGrid CUs. Only a 1-D grid can be padded; otherwise the probe
        // is disabled for this launch. !groupedGemm mirrors the codegen gate.
        if(internalArgsSupport.occupancyProbe && !problemType.groupedGemm)
        {
            auto const&    params    = problem.getParams();
            void*          probeAddr = params.occupancyProbeAddr();
            const uint32_t minGrid   = params.occupancyProbeMinGrid();
            auto&          wg        = rv.numWorkGroups;
            const size_t   realGrid  = static_cast<size_t>(wg.x) * wg.y * wg.z;

            const bool needsPad = probeAddr && realGrid < minGrid;
            const bool canPad   = wg.y == 1 && wg.z == 1;
            if(needsPad && !canPad)
                probeAddr = nullptr;

            rv.occupancyProbe = probeAddr != nullptr;
            rv.args.appendAligned<void*>("ProbeAddr", probeAddr);
            rv.args.append<uint32_t>("ProbeEpoch", params.occupancyProbeEpoch());
            rv.args.append<uint32_t>("ProbeGrid", static_cast<uint32_t>(realGrid));

            // Grow only the dispatch; the kernargs above keep the real grid.
            if(needsPad && canPad)
            {
                wg.x              = minGrid;
                rv.numWorkItems.x = rv.workGroupSize.x * minGrid;
            }
        }

        if(problemType.stochasticRounding)
        {
            // generate seed from random generator
            std::random_device                      rd;
            std::mt19937                            gen(rd());
            std::uniform_int_distribution<uint32_t> distribution(0, 0xFFFFFFFF);
            uint32_t                                seed = distribution(gen);
            rv.args.append<uint32_t>("RNDSeed", seed);
        }
        rv.codeObjectFile = codeObjectFilename.load();
        return rv;
    }

    StreamK::ArgumentSlots
        ContractionSolution::calculateStreamKArgs(StreamK::WorkAssignment mode,
                                                  Hardware const&         hardware,
                                                  Problem const&          problem,
                                                  StreamKSettings const&  launch,
                                                  dim3 const&             tiles,
                                                  uint32_t                itersPerTile) const
    {
        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
        assert(pAMDGPU);

        const size_t numTiles = tiles.x * tiles.y * tiles.z;
        // Capability AND mode: a kernel without the runtime gate never sees the bit.
        const bool uniformSummationOrder
            = internalArgsSupport.perTileExtraIters && problem.getParams().uniformSummationOrder() != 0;
        const size_t kGranularity = skKGranularity();

        const bool isHybridDynamic
            = mode == StreamK::WorkAssignment::Hybrid && streamK5EffectiveDynamic(problem, hardware);

        // The data-parallel clamp packs as parallel with a split of 1.
        const auto reduction = customDataParallelClamp(launch.reduction)
                                   ? origami::reduction_t::parallel
                                   : launch.reduction;

        if(mode != StreamK::WorkAssignment::DynamicWorkQueue && !isHybridDynamic)
            return {StreamK::Static::calculateKernelArgs(
                numTiles,
                itersPerTile,
                launch.grid,
                reduction,
                pAMDGPU->skFullTiles,
                uniformSummationOrder,
                streamKUniformOrderDataParallel(
                    problem,
                    hardware,
                    numTiles,
                    launch.grid,
                    mode == StreamK::WorkAssignment::Hybrid ? &isHybridDynamic : nullptr),
                kGranularity)};

        auto dynamicStreamkArgs = StreamK::Dynamic::calculateKernelArgs(
            hardware, streamKDynamicDecomposition(problem, hardware, numTiles), launch.grid);
        if(isHybridDynamic)
        {
            TENSILE_ASSERT_EXC(
                (dynamicStreamkArgs.tiles & StreamK::Slot2Bits::TileReservedMask) == 0u
                && "Hybrid dynamic skTiles collides with mode/magic bits");
            dynamicStreamkArgs.tiles |= StreamK::Slot2Bits::HybridModeBit;
        }
        return {dynamicStreamkArgs};
    }

    StreamK::ArgumentCache const&
        ContractionSolution::getStreamKArgs(std::optional<StreamK::ArgumentCache>& cache,
                                            StreamK::WorkAssignment                mode,
                                            Hardware const&                        hardware,
                                            Problem const&                         problem,
                                            StreamKSettings const&                 launch,
                                            dim3 const&                            tiles) const
    {
        if(!cache.has_value())
        {
            TENSILE_ASSERT_EXC(sizeMapping.depthU != 0 && "custom kernel has no DepthU");
            const auto itersPerTile
                = static_cast<uint32_t>(std::max(size_t{1}, problem.getItersPerTile(sizeMapping)));
            return cache.emplace(StreamK::ArgumentCache{
                mode, calculateStreamKArgs(mode, hardware, problem, launch, tiles, itersPerTile)});
        }

        if(mode != cache.value().family)
            throw std::runtime_error(concatenate("Custom kernel ",
                                                 customKernel.name,
                                                 " mixes StreamK argument families: ",
                                                 toString(cache.value().family),
                                                 " and ",
                                                 toString(mode)));
        return cache.value();
    }

    WorkspaceRouting
        ContractionSolution::workspaceRouting(size_t                          resolvedAccumulation,
                                              size_t                          gsu,
                                              PersistentLaunchSettings const& launch) const
    {
        WorkspaceRouting routing;

        if(!sizeMapping.isStreamK())
        {
            if(gsu > 1)
            {
                const bool singleWSD = resolvedAccumulation == 1
                                       && (problemType.computeType != problemType.dType
                                           || problemType.activationType != ActivationType::None);
                const bool multipleBuffer = resolvedAccumulation == 2;
                const bool singleKernel   = resolvedAccumulation == 3;
                routing.useWsC      = singleWSD || multipleBuffer;
                routing.useWsD      = singleWSD || multipleBuffer || singleKernel;
                routing.useWsStride = !singleKernel;
            }
        }
        else if(launch.reduction == origami::reduction_t::parallel)
        {
            routing.useWsC      = true;
            routing.useWsD      = true;
            routing.useWsStride = true;
        }

        return routing;
    }

    ContractionSolution::CustomCallSchedule
        ContractionSolution::customCallSchedule(Problem const&     problem,
                                                Hardware const&    hardware,
                                                GSUSettings const& gsuSettings) const
    {
        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
        assert(pAMDGPU);

        CustomCallSchedule schedule;

        int&      computeUnits = schedule.computeUnits;
        uint32_t& autoGsuVal   = schedule.autoGsuVal;
        uint32_t& gsu          = schedule.gsu;

        // A persistent kernel strides by its ComputeUnits kernarg, so it and the
        // ComputeUnits grid must be the same value. Cap it like Tensile's persistent
        // grids, by the caller's SM-count target and persistentMaxCUs.
        computeUnits = pAMDGPU->computeUnitCount;
        if(problem.getParams().smCountTarget() > 0)
            computeUnits = std::min(computeUnits, problem.getParams().smCountTarget());
        if(pAMDGPU->persistentMaxCUs > 0)
            computeUnits = std::min(computeUnits, pAMDGPU->persistentMaxCUs);
        computeUnits = std::max(1, computeUnits);

        // Resolved once, and only for a kernel that reads it: the launch geometry
        // and the numWGs kernarg are the same value by construction, and so is
        // the workspace sized from it. The grid itself lives in StreamK.cpp.
        if(usesRocRollerStreamK())
            schedule.rocRollerGrid = rocRollerStreamKCheckedGrid(problem, hardware);

        calculateTiles(schedule.tiles, problem);

        autoGsuVal = calculateAutoGSU(problem, &hardware);
        gsu        = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal;
        schedule.resolvedAccumulation = gsuSettings.globalAccumulation;

        return schedule;
    }

    void ContractionSolution::customCallGrid(KernelInvocation&                       rv,
                                             dim3 const&                             threads,
                                             vector3<CustomGridSize> const&          grid,
                                             size_t                                  bands,
                                             std::vector<CustomArgDefinition> const& args,
                                             Problem const&                          problem,
                                             CustomCallSchedule const&               schedule,
                                             PersistentLaunchSettings const&         launch) const
    {
        auto const&    tiles        = schedule.tiles;
        const uint32_t gsu          = schedule.gsu;
        const int      computeUnits = schedule.computeUnits;

        rv.workGroupSize.x = threads.x;
        rv.workGroupSize.y = threads.y;
        rv.workGroupSize.z = threads.z;

        auto assignGridSize = [&](size_t& dim, CustomGridSize size) {
            switch(size)
            {
                case CustomGridSize::One:
                    dim = 1;
                    break;
                case CustomGridSize::TilesX:
                    dim = tiles.x;
                    break;
                case CustomGridSize::TilesY:
                    dim = tiles.y;
                    break;
                case CustomGridSize::Batch:
                    dim = tiles.z;
                    break;
                case CustomGridSize::TilesXY:
                    dim = tiles.x * tiles.y;
                    break;
                case CustomGridSize::TilesXYBatch:
                    dim = tiles.x * tiles.y * tiles.z;
                    break;
                case CustomGridSize::TilesXYBatchGSU:
                    dim = tiles.x * tiles.y * tiles.z * (gsu > 0 ? gsu : 1);
                    break;
                case CustomGridSize::TilesYGSU:
                    dim = tiles.y * (gsu > 0 ? gsu : 1);
                    break;
                case CustomGridSize::PersistentWithBatch:
                case CustomGridSize::StreamKWithBatch:
                    // generateCustomCall is only used for handwritten/external
                    // custom kernels; Tensile-generated kernels are routed to
                    // generateSingleCall in solve().  For a batched handwritten
                    // Stream-K custom kernel, launch.grid is per-batch and must be
                    // expanded by the batch tile count.
                    dim = launch.grid * tiles.z;
                    break;
                case CustomGridSize::PersistentNoBatch:
                case CustomGridSize::PersistentGrid:
                case CustomGridSize::StreamKNoBatch:
                    dim = launch.grid;
                    break;
                case CustomGridSize::ComputeUnits:
                    dim = static_cast<size_t>(computeUnits);
                    break;
                case CustomGridSize::RocRollerStreamKGrid:
                    dim = static_cast<size_t>(schedule.rocRollerGrid.value());
                    break;
                case CustomGridSize::TilesK:
                    dim = customTilesK(problem);
                    break;
                case CustomGridSize::TilesBands:
                    if(bands == 0)
                        throw std::runtime_error(
                            "TilesBands grid needs bands > 0; the main kernel passes 0");
                    dim = tiles.x * tiles.y * tiles.z * bands;
                    break;
                default:
                    throw std::runtime_error(concatenate("Invalid CustomGridSize value: ", static_cast<int>(size)));
                    break;
            }
        };

        assignGridSize(rv.numWorkGroups.x, grid.x);
        assignGridSize(rv.numWorkGroups.y, grid.y);
        assignGridSize(rv.numWorkGroups.z, grid.z);

        bool enableCluster = (sizeMapping.clusterDim.x > 1 || sizeMapping.clusterDim.y > 1);
        if(internalArgsSupport.persistentLoopArgsVersion == 1 && enableCluster)
        {
            // DataParallel version-1 cluster kernels fold hardware clusters into
            // cluster ranks. Match the generated-kernel launch.
            const size_t clusters = launch.grid
                / checkedMultiply(sizeMapping.clusterDim.x, sizeMapping.clusterDim.y);
            rv.numWorkGroups = spatialClusterLaunch(clusters, sizeMapping.clusterDim);
        }
        bool hasNumWorkGroupsArg = std::any_of(
            args.begin(), args.end(),
            [](auto const& a) { return a.semantic == CustomArgSemantic::NumWorkGroups; });
        if(!enableCluster && hasNumWorkGroupsArg && internalArgsSupport.version >= 1)
        {
            rv.numWorkGroups.x *= (rv.numWorkGroups.y * rv.numWorkGroups.z);
            rv.numWorkGroups.y = 1;
            rv.numWorkGroups.z = 1;
        }

        rv.numWorkItems.x = rv.workGroupSize.x * rv.numWorkGroups.x;
        rv.numWorkItems.y = rv.workGroupSize.y * rv.numWorkGroups.y;
        rv.numWorkItems.z = rv.workGroupSize.z * rv.numWorkGroups.z;
    }

    template <bool T_Debug>
    void ContractionSolution::packCustomArgs(KernelInvocation&                       rv,
                                             std::vector<CustomArgDefinition> const& args,
                                             Problem const&                          problem,
                                             ContractionInputs const&                inputs,
                                             Hardware const&                         hardware,
                                             PersistentLaunchSettings const&         launch,
                                             CustomCallSchedule const&               schedule) const
    {
        const int      computeUnits         = schedule.computeUnits;
        auto const&    tiles                = schedule.tiles;
        const uint32_t autoGsuVal           = schedule.autoGsuVal;
        const uint32_t gsu                  = schedule.gsu;
        const size_t   resolvedAccumulation = schedule.resolvedAccumulation;
        const uint32_t numTiles = static_cast<uint32_t>(tiles.x * tiles.y * tiles.z);
        uint32_t       skSplitFactor = 0;
        if(launch.reduction == origami::reduction_t::parallel && numTiles > 0)
            skSplitFactor = static_cast<uint32_t>(launch.grid / numTiles);
        else if(customDataParallelClamp(launch.reduction))
            skSplitFactor = 1;

        auto [autoWGM, autoWGMXCC, autoWGMXCCCHUNK, autoWGMXCCSPLITK]
            = calculateAutoWGM(problem, &hardware, launch.grid);
        auto [autoStaggerUMapping, autoStaggerU, autoStaggerUStrideShift] = calculateAutoStaggerU(problem, &hardware, launch.grid, autoWGM);
        AdaptiveGemmNTAB ntab = calculateAdaptiveGemmNTAB(problem, &hardware);
        uint32_t internalArg0 = 0;
        uint32_t internalArg1 = 0;
        calculateInternalArgs<T_Debug>(internalArg0, internalArg1, &hardware, problem.getParams(), autoWGM, autoWGMXCC, autoWGMXCCCHUNK, autoWGMXCCSPLITK, autoStaggerUMapping, autoStaggerU, autoStaggerUStrideShift, autoGsuVal, ntab);

        uint32_t debugPattern = 0xDB000001;

        // For multi-buffer GSU the kernel writes to the GSU workspace and
        // expects strides derived from d.sizes() (matching the legacy
        // `strideW_D`/`strideW_C` layout used in singleCallArgs on develop).
        // Otherwise the regular tensor strides apply: Stream-K parallel
        // partials are reached through AddressWorkspace, never C or D.
        const WorkspaceRouting routing
            = sizeMapping.isStreamK() ? WorkspaceRouting{}
                                      : workspaceRouting(resolvedAccumulation, gsu, launch);
        const bool         useWSStride = routing.useWsStride;
        size_t startStrideCD = problemType.useInitialStridesCD ? 0 : 1;
        const bool usesDataParallelArgsV1 = internalArgsSupport.persistentLoopArgsVersion == 1;
        const size_t descriptorStrideAB = usesDataParallelArgsV1 && problemType.useInitialStridesAB ? 0 : 1;
        const size_t descriptorStrideCD = usesDataParallelArgsV1 ? startStrideCD : 1;
        bool         sparseA = problemType.sparse == 1;
        bool         sparseB = problemType.sparse == 2;
        auto const&  descriptorA = sparseA ? problem.compressed() : problem.a();
        auto const&  descriptorB = sparseB ? problem.compressed() : problem.b();

        // StrideScaleA0/B0 is the row stride of the scale buffer the caller
        // actually passes. mxsa()/mxsb() describe gfx950's padded layout, so a
        // caller whose buffer is packed takes the stride from the unpadded
        // shape. With K=96 and a block of 32, a packed row holds 3 scales and
        // the stride is 3, while the padded descriptor says 8.
        //
        // customKernelMXScaleAIsPacked()/BIsPacked() name that caller, one
        // operand at a time. hipBLASLt sets it for every MX format except the
        // pre-swizzled Block_32_UE8M0_32_8_EXT, whose buffer is the padded
        // gfx950 layout. The TensileLite benchmark client leaves it false when
        // it allocated the padded buffer. In both cases the descriptor stride
        // is already the one the kernel must use.
        // StrideScaleA1/B1, the batch stride, follows the same rule. No shipped
        // rocRoller kernel reads it, and those kernels run a single batch.
        auto scaleStrideFor = [&](TensorDescriptor const& scaleDesc,
                                  TensorDescriptor const& dataDesc,
                                  bool                    packed,
                                  size_t                  boundIdx,
                                  size_t                  mxBlock,
                                  size_t                  idx) -> size_t {
            if(!packed)
                return scaleDesc.strides()[idx];
            std::vector<size_t> sizes = dataDesc.sizes();
            if(mxBlock && boundIdx < sizes.size())
                sizes[boundIdx] = CeilDivide(sizes[boundIdx], mxBlock);
            size_t stride = 1;
            for(size_t i = 0; i < idx && i < sizes.size(); i++)
                stride *= sizes[i];
            return stride;
        };
        void const*  aAddress = sparseA ? inputs.compressed : inputs.a;
        void const*  bAddress = sparseB ? inputs.compressed : inputs.b;

        const bool pointerArrayBatch
            = problem.batchMode() == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY;

        auto wsStrideForIdx = [&](size_t idx) -> size_t {
            // Mirrors the develop accumulator: stride[startStrideCD] = sizes[0],
            // and each subsequent stride multiplies in the next size.
            size_t s = startStrideCD ? problem.d().sizes()[0] : 1;
            for(size_t i = startStrideCD; i < idx; ++i)
                s *= problem.d().sizes()[i];
            return s;
        };

        if constexpr(T_Debug)
        {
            std::cout << "Custom call arguments:" << std::endl;
        }

        std::optional<StreamK::ArgumentCache> streamK;

        // rocRoller workgroup-mapping kernels read M, N, the macrotile, and
        // WGM. hipBLASLt supplies DEFAULT_WGM (2). Computed only if a custom
        // kernel argument asks for one of those semantics.
        std::optional<RocRollerWgmKernargs> wgmKernargs;
        auto wgmKernarg = [&]() -> RocRollerWgmKernargs const& {
            if(!wgmKernargs)
            {
                if(problem.problemSizes().size() < 2)
                    throw std::runtime_error(
                        "rocRoller WGM kernargs need M and N problem sizes");
                wgmKernargs = evaluateRocRollerWgmKernargs(
                    static_cast<int64_t>(problem.problemSizes()[0]),
                    static_cast<int64_t>(problem.problemSizes()[1]),
                    customKernel.macrotile.x,
                    customKernel.macrotile.y,
                    RocRollerDefaultWgm);
            }
            return *wgmKernargs;
        };

        // rocRoller Stream-K kernels read M, N, K, the macrotile and the grid.
        // Same memoisation: computed only if a custom kernel argument asks for
        // one of these semantics.
        std::optional<RocRollerStreamKKernargs> skKernargs;
        auto skKernarg = [&]() -> RocRollerStreamKKernargs const& {
            if(!skKernargs)
            {
                if(problem.problemSizes().size() < 3)
                    throw std::runtime_error(
                        "rocRoller Stream-K kernargs need M, N and K problem sizes");
                skKernargs = evaluateRocRollerStreamKKernargs(
                    static_cast<int64_t>(problem.problemSizes()[0]),
                    static_cast<int64_t>(problem.problemSizes()[1]),
                    static_cast<int64_t>(problem.problemSizes()[problem.problemSizes().size() - 1]),
                    customKernel.macrotile.x,
                    customKernel.macrotile.y,
                    customKernel.macrotile.z,
                    schedule.rocRollerGrid.value());
            }
            return *skKernargs;
        };

        for(auto const& arg : args)
        {
            if constexpr(T_Debug)
            {
                std::cout << "Type: " << toString(arg.type) << " Semantic: " << toString(arg.semantic) << std::endl;
            }

            switch(arg.semantic)
            {
                // ---- Core GEMM problem args ----
                case CustomArgSemantic::SizeFree0:
                    rv.args.appendCustomType("SizeFree0", problem.problemSizes()[0], arg.type);
                    break;
                case CustomArgSemantic::SizeFree1:
                    rv.args.appendCustomType("SizeFree1", problem.problemSizes()[1], arg.type);
                    break;
                case CustomArgSemantic::SizeFree2:
                    rv.args.appendCustomType("SizeFree2", problem.problemSizes()[2], arg.type);
                    break;
                case CustomArgSemantic::SizeFree3:
                    rv.args.appendCustomType("SizeFree3", problem.problemSizes()[3], arg.type);
                    break;
                case CustomArgSemantic::SizeSum:
                    rv.args.appendCustomType("SizeSum", problem.problemSizes()[problem.problemSizes().size() - 1], arg.type);
                    break;
                case CustomArgSemantic::SizeSumDiv2:
                    rv.args.appendCustomType("SizeSumDiv2", problem.problemSizes()[problem.problemSizes().size() - 1] / 2, arg.type);
                    break;
                // size() is unsigned, so a problem with too few dimensions would wrap the
                // index to a huge value and read out of bounds; fall back to 1 (an
                // identity summation extent) instead.
                case CustomArgSemantic::SizeSum1:
                    rv.args.appendCustomType(
                        "SizeSum1",
                        problem.problemSizes().size() >= 2
                            ? problem.problemSizes()[problem.problemSizes().size() - 2]
                            : 1,
                        arg.type);
                    break;
                case CustomArgSemantic::SizeSum2:
                    rv.args.appendCustomType(
                        "SizeSum2",
                        problem.problemSizes().size() >= 3
                            ? problem.problemSizes()[problem.problemSizes().size() - 3]
                            : 1,
                        arg.type);
                    break;
                // rocRoller sizes A's scale tensor {M, K / block} and reads the
                // second extent; the division truncates as it does there.
                case CustomArgSemantic::SizeSumScaleA:
                    if(problem.mxBlockA() == 0)
                        throw std::runtime_error(
                            "SizeSumScaleA needs an MX block size for A");
                    rv.args.appendCustomType(
                        "SizeSumScaleA",
                        problem.problemSizes()[problem.problemSizes().size() - 1]
                            / problem.mxBlockA(),
                        arg.type);
                    break;
                case CustomArgSemantic::StrideA0:
                    rv.args.appendCustomType("StrideA0", descriptorA.strides()[descriptorStrideAB], arg.type);
                    break;
                case CustomArgSemantic::StrideA1:
                    rv.args.appendCustomType("StrideA1", descriptorA.strides()[descriptorStrideAB + 1], arg.type);
                    break;
                case CustomArgSemantic::StrideA2:
                    rv.args.appendCustomType("StrideA2", descriptorA.strides()[descriptorStrideAB + 2], arg.type);
                    break;
                case CustomArgSemantic::StrideB0:
                    rv.args.appendCustomType("StrideB0", descriptorB.strides()[descriptorStrideAB], arg.type);
                    break;
                case CustomArgSemantic::StrideB1:
                    rv.args.appendCustomType("StrideB1", descriptorB.strides()[descriptorStrideAB + 1], arg.type);
                    break;
                case CustomArgSemantic::StrideB2:
                    rv.args.appendCustomType("StrideB2", descriptorB.strides()[descriptorStrideAB + 2], arg.type);
                    break;
                case CustomArgSemantic::StrideC0:
                    rv.args.appendCustomType("StrideC0",
                        useWSStride ? wsStrideForIdx(1) : problem.c().strides()[descriptorStrideCD],
                        arg.type);
                    break;
                case CustomArgSemantic::StrideC1:
                    rv.args.appendCustomType("StrideC1",
                        useWSStride ? wsStrideForIdx(2) : problem.c().strides()[descriptorStrideCD + 1],
                        arg.type);
                    break;
                case CustomArgSemantic::StrideC2:
                    rv.args.appendCustomType("StrideC2",
                        useWSStride ? wsStrideForIdx(3) : problem.c().strides()[descriptorStrideCD + 2],
                        arg.type);
                    break;
                case CustomArgSemantic::StrideD0:
                    rv.args.appendCustomType("StrideD0",
                        useWSStride ? wsStrideForIdx(1) : problem.d().strides()[descriptorStrideCD],
                        arg.type);
                    break;
                case CustomArgSemantic::StrideD1:
                    rv.args.appendCustomType("StrideD1",
                        useWSStride ? wsStrideForIdx(2) : problem.d().strides()[descriptorStrideCD + 1],
                        arg.type);
                    break;
                case CustomArgSemantic::StrideD2:
                    rv.args.appendCustomType("StrideD2",
                        useWSStride ? wsStrideForIdx(3) : problem.d().strides()[descriptorStrideCD + 2],
                        arg.type);
                    break;
                case CustomArgSemantic::StrideE0:
                    rv.args.appendCustomType("StrideE0", problem.tensor(ContractionProblemGemm::TENSOR::E).strides()[descriptorStrideCD], arg.type);
                    break;
                case CustomArgSemantic::StrideE1:
                    rv.args.appendCustomType("StrideE1", problem.tensor(ContractionProblemGemm::TENSOR::E).strides()[descriptorStrideCD + 1], arg.type);
                    break;
                case CustomArgSemantic::StrideE2:
                    rv.args.appendCustomType("StrideE2", problem.tensor(ContractionProblemGemm::TENSOR::E).strides().at(descriptorStrideCD + 2), arg.type);
                    break;
                case CustomArgSemantic::StrideScaleA0:
                {
                    size_t scaleStride = scaleStrideFor(problem.mxsa(),
                                                        problem.a(),
                                                        problem.customKernelMXScaleAIsPacked(),
                                                        problem.boundIndices()[0].a,
                                                        problem.mxBlockA(),
                                                        descriptorStrideAB);
                    rv.args.appendCustomType("StrideScaleA0", scaleStride, arg.type);
                    break;
                }
                case CustomArgSemantic::StrideScaleA1:
                {
                    size_t batchStride = problem.customKernelMXScaleAIsPacked()
                        ? scaleStrideFor(problem.mxsa(),
                                         problem.a(),
                                         true,
                                         problem.boundIndices()[0].a,
                                         problem.mxBlockA(),
                                         descriptorStrideAB + 1)
                        : (usesDataParallelArgsV1
                               ? problem.mxsa().strides()[descriptorStrideAB + 1]
                               : preSwizzledScaleBatchStride(problem.mxsa(), "StrideScaleA1"));
                    rv.args.appendCustomType("StrideScaleA1", batchStride, arg.type);
                    break;
                }
                case CustomArgSemantic::StrideScaleB0:
                {
                    size_t scaleStride = scaleStrideFor(problem.mxsb(),
                                                        problem.b(),
                                                        problem.customKernelMXScaleBIsPacked(),
                                                        problem.boundIndices()[0].b,
                                                        problem.mxBlockB(),
                                                        descriptorStrideAB);
                    rv.args.appendCustomType("StrideScaleB0", scaleStride, arg.type);
                    break;
                }
                case CustomArgSemantic::StrideScaleB1:
                {
                    size_t batchStride = problem.customKernelMXScaleBIsPacked()
                        ? scaleStrideFor(problem.mxsb(),
                                         problem.b(),
                                         true,
                                         problem.boundIndices()[0].b,
                                         problem.mxBlockB(),
                                         descriptorStrideAB + 1)
                        : (usesDataParallelArgsV1
                               ? problem.mxsb().strides()[descriptorStrideAB + 1]
                               : preSwizzledScaleBatchStride(problem.mxsb(), "StrideScaleB1"));
                    rv.args.appendCustomType("StrideScaleB1", batchStride, arg.type);
                    break;
                }
                case CustomArgSemantic::StrideScaleA2:
                    rv.args.appendCustomType("StrideScaleA2", problem.mxsa().strides().at(descriptorStrideAB + 2), arg.type);
                    break;
                case CustomArgSemantic::StrideScaleB2:
                    rv.args.appendCustomType("StrideScaleB2", problem.mxsb().strides().at(descriptorStrideAB + 2), arg.type);
                    break;
                // Computed in integers: a float product rounds to 24 bits and corrupts large strides.
                case CustomArgSemantic::StrideA0Bytes:
                    rv.args.appendCustomType("StrideA0Bytes",
                        checkedByteStride(multiplyElementSize(descriptorA.strides()[1], descriptorA.elementBytes()),
                                          arg.type,
                                          "StrideA0Bytes"),
                        arg.type);
                    break;
                case CustomArgSemantic::StrideB0Bytes:
                    rv.args.appendCustomType("StrideB0Bytes",
                        checkedByteStride(multiplyElementSize(descriptorB.strides()[1], descriptorB.elementBytes()),
                                          arg.type,
                                          "StrideB0Bytes"),
                        arg.type);
                    break;
                case CustomArgSemantic::StrideC0Bytes:
                    rv.args.appendCustomType("StrideC0Bytes",
                        checkedByteStride(multiplyElementSize(problem.c().strides()[1], problem.c().elementBytes()),
                                          arg.type,
                                          "StrideC0Bytes"),
                        arg.type);
                    break;
                case CustomArgSemantic::StrideD0Bytes:
                    rv.args.appendCustomType("StrideD0Bytes",
                        checkedByteStride(multiplyElementSize(problem.d().strides()[1], problem.d().elementBytes()),
                                          arg.type,
                                          "StrideD0Bytes"),
                        arg.type);
                    break;
                case CustomArgSemantic::StrideMetadata0:
                    rv.args.appendCustomType("StrideMetadata0", problem.metadata().strides()[descriptorStrideAB], arg.type);
                    break;
                case CustomArgSemantic::StrideMetadata1:
                    rv.args.appendCustomType("StrideMetadata1", problem.metadata().strides()[descriptorStrideAB + 1], arg.type);
                    break;
                case CustomArgSemantic::StrideMetadata2:
                    rv.args.appendCustomType("StrideMetadata2", problem.metadata().strides().at(descriptorStrideAB + 2), arg.type);
                    break;
                case CustomArgSemantic::StrideCK:
                {
                    size_t splitKStride = 0;
                    if(gsu > 1)
                        splitKStride = problem.d().sizes()[0] * problem.d().sizes()[1];
                    rv.args.appendCustomType("StrideCK", splitKStride, arg.type);
                    break;
                }
                // The lowercase names are load-bearing: KernelArguments::append matches
                // on "alpha"/"beta" to promote a sub-32-bit compute type to 32 bits, which
                // is what a custom kernel's declared 32-bit scalar slot expects. Spelling
                // them any other way emits the narrow type instead and shifts every
                // argument that follows.
                case CustomArgSemantic::Alpha:
                    rv.args.append("alpha", inputs.alpha, problem.alphaType());
                    break;
                case CustomArgSemantic::Beta:
                    if(internalArgsSupport.persistentLoopArgsVersion == 1 && !problemType.useBeta)
                        rv.args.append("beta", 0.0f, problem.betaType());
                    else
                        rv.args.append("beta", inputs.beta, problem.betaType());
                    break;
                case CustomArgSemantic::ComputeUnits:
                    rv.args.appendCustomType("ComputeUnits", computeUnits, arg.type);
                    break;
                case CustomArgSemantic::SplitK:
                {
                    // AITER kernel expects log2(GSU) rather than the raw GSU value.
                    // Derive it from the runtime-effective gsu, not sizeMapping's
                    // compiled-in value: a user-specified or adaptively-downgraded GSU
                    // must agree with the grid/workspace sizing and with StrideCK above.
                    uint32_t remaining = gsu;
                    uint32_t splitK    = 0;
                    if(remaining > 1)
                    {
                        while(remaining >>= 1)
                            splitK++;
                    }
                    rv.args.appendCustomType("SplitK", splitK, arg.type);
                    break;
                }
                case CustomArgSemantic::OutputBF16:
                {
                    uint32_t isBF16 = (problem.d().dataType() == rocisa::DataType::BFloat16) ? 1 : 0;
                    rv.args.appendCustomType("OutputBF16", isBF16, arg.type);
                    break;
                }
                case CustomArgSemantic::Padding:
                    rv.args.template append<uint32_t>("Padding", 0);
                    break;
                case CustomArgSemantic::ConstantZero:
                    rv.args.appendCustomType("ConstantZero", 0, arg.type);
                    break;
                case CustomArgSemantic::ConstantOne:
                    rv.args.appendCustomType("ConstantOne", 1, arg.type);
                    break;
                case CustomArgSemantic::DebugPattern:
                    rv.args.template append<uint32_t>("DebugPattern", debugPattern);
                    ++debugPattern;
                    break;

                // ---- Pointer args ----
                case CustomArgSemantic::AddressA:
                    rv.args.template append<void const*>(
                        "AddressA",
                        usesDataParallelArgsV1
                            ? (!problemType.stridedBatched || (pointerArrayBatch && inputs.batchA)
                                   ? static_cast<void const*>(inputs.batchA)
                                   : aAddress)
                            : aAddress);
                    break;
                case CustomArgSemantic::AddressB:
                    rv.args.template append<void const*>(
                        "AddressB",
                        usesDataParallelArgsV1
                            ? (!problemType.stridedBatched || (pointerArrayBatch && inputs.batchB)
                                   ? static_cast<void const*>(inputs.batchB)
                                   : bAddress)
                            : bAddress);
                    break;
                case CustomArgSemantic::AddressC:
                {
                    if(routing.useWsC)
                        rv.args.template append<void const*>("AddressC", inputs.ws);
                    else
                        rv.args.template append<void const*>(
                            "AddressC",
                            usesDataParallelArgsV1 && (!problemType.stridedBatched || (pointerArrayBatch && inputs.batchC))
                                ? static_cast<void const*>(inputs.batchC) : inputs.c);
                    break;
                }
                case CustomArgSemantic::AddressD:
                {
                    if(routing.useWsD)
                        rv.args.template append<void const*>("AddressD", inputs.ws);
                    else
                        rv.args.template append<void const*>(
                            "AddressD",
                            usesDataParallelArgsV1 && (!problemType.stridedBatched || (pointerArrayBatch && inputs.batchD))
                                ? static_cast<void const*>(inputs.batchD) : inputs.d);
                    break;
                }
                case CustomArgSemantic::AddressE:
                    rv.args.template append<void const*>("AddressE", inputs.e);
                    break;
                case CustomArgSemantic::AddressMetadata:
                    rv.args.template append<void const*>("AddressMetadata", inputs.metadata);
                    break;
                case CustomArgSemantic::AddressWorkspace:
                    rv.args.template append<void const*>(toString(arg.semantic), inputs.ws);
                    break;
                case CustomArgSemantic::AddressFlags:
                    if(launch.reduction == origami::reduction_t::parallel
                       || customDataParallelClamp(launch.reduction))
                        rv.args.template append<void*>("AddressFlags", nullptr);
                    else
                        rv.args.template append<void*>("AddressFlags", inputs.Synchronizer);
                    break;
                case CustomArgSemantic::AddressSynchronizer:
                    rv.args.template append<void const*>("AddressSynchronizer", inputs.Synchronizer);
                    break;
                case CustomArgSemantic::AddressTD:
                    rv.args.template append<void const*>("AddressTD", inputs.d);
                    break;
                case CustomArgSemantic::AddressScaleZeroA:
                    rv.args.template append<void const*>("AddressScaleZeroA", inputs.scaleZeroA);
                    break;
                case CustomArgSemantic::ScaleBlockSizeA:
                    rv.args.appendCustomType("groupSize", problem.scaleBlockSizeA(), arg.type);
                    break;
                case CustomArgSemantic::AddressScaleA:
                    rv.args.template append<void const*>("AddressScaleA", inputs.scaleA);
                    break;
                case CustomArgSemantic::AddressScaleB:
                    rv.args.template append<void const*>("AddressScaleB", inputs.scaleB);
                    break;
                case CustomArgSemantic::AddressScaleC:
                    rv.args.template append<void const*>("AddressScaleC", inputs.scaleC);
                    break;
                case CustomArgSemantic::AddressScaleD:
                    rv.args.template append<void const*>("AddressScaleD", inputs.scaleD);
                    break;
                case CustomArgSemantic::AddressMXScaleA:
                    rv.args.template append<void const*>("AddressMXScaleA", inputs.mxsa);
                    break;
                case CustomArgSemantic::AddressMXScaleB:
                    rv.args.template append<void const*>("AddressMXScaleB", inputs.mxsb);
                    break;
                case CustomArgSemantic::AddressScaleAlphaVec:
                    rv.args.template append<void const*>("AddressScaleAlphaVec", inputs.scaleAlphaVec);
                    break;
                case CustomArgSemantic::AddressBias:
                    if(problemType.useGradient
                       && problem.biasSrc() == ContractionProblemGemm::TENSOR::D
                       && inputs.bias != nullptr)
                        rv.args.template append<void const*>("AddressBias", inputs.ws);
                    else
                        rv.args.template append<void const*>(
                            "AddressBias",
                            usesDataParallelArgsV1 && !problemType.stridedBatched
                                ? static_cast<void const*>(inputs.batchBias) : inputs.bias);
                    break;
                case CustomArgSemantic::AddressGateResidual:
                    if(problemType.stridedBatched)
                        rv.args.template append<void const*>("gateResidual", inputs.gateResidual);
                    else
                        rv.args.template append<void const* const*>("batchGateResidual", inputs.batchGateResidual);
                    break;
                case CustomArgSemantic::GateResidualType:
                    rv.args.template append<uint32_t>(
                        "gate_type",
                        static_cast<uint32_t>(
                            problem.useGateResidual()
                                ? problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL).dataType()
                                : problemType.gateResidualDataTypeWhiteList.at(0)));
                    break;
                case CustomArgSemantic::StrideGate0:
                case CustomArgSemantic::StrideGate1:
                case CustomArgSemantic::StrideGate2:
                {
                    auto index = startStrideCD + static_cast<size_t>(arg.semantic)
                                 - static_cast<size_t>(CustomArgSemantic::StrideGate0);
                    auto const& gate = problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL);
                    rv.args.template append<uint32_t>(toString(arg.semantic),
                                                       problem.useGateResidual() ? gate.strides().at(index) : 0);
                    break;
                }
                case CustomArgSemantic::DeltaPeerD:
                    rv.args.template append<int64_t>("DeltaPeerD", peerDDistance(inputs));
                    break;
                case CustomArgSemantic::AddressAmaxOut:
                    rv.args.template append<void const*>("AddressAmaxOut", inputs.amaxD);
                    break;
                case CustomArgSemantic::AmaxWS:
                    rv.args.template append<void const*>("AmaxWS", inputs.ws);
                    break;
                case CustomArgSemantic::AmaxSync:
                    rv.args.template append<void const*>(toString(arg.semantic), inputs.Synchronizer);
                    break;
                case CustomArgSemantic::Synchronizer:
                    // Real buffer only in MBSK mode; otherwise the reduction happens in a
                    // separate kernel and the pointer must be null.
                    rv.args.template append<void const*>(
                        "Synchronizer",
                        resolvedAccumulation == 3 ? inputs.Synchronizer : nullptr);
                    break;
                case CustomArgSemantic::DebugBuffer:
                    rv.args.template append<void const*>("DebugBuffer", nullptr);
                    break;

                // ---- Kernel metadata args ----
                case CustomArgSemantic::GemmInfo:
                {
                    uint32_t gemmCount = 1;
                    // Encode argType (high 2 bits) so the kernel can distinguish
                    // single/strided-batched (0) from general-batched POINTER_ARRAY (3).
                    // Matches the legacy generateSingleCall encoding used by the
                    // assembly kernel's ArgType branch (cf. KernelWriterAssembly.py), except
                    // the pure-gemm bit 29: custom kernels never have SupportPureGemmArgBit.
                    uint32_t argType = (problem.batchMode()
                                        == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY)
                                           ? 3u
                                           : static_cast<uint32_t>(KERNELARGTYPE::NORMAL);
                    gemmCount = (gemmCount & 0x3FFFFFFF) | (argType << 30);
                    rv.args.template append<uint32_t>("gemm_count", gemmCount);
                    break;
                }
                case CustomArgSemantic::GemmCount:
                    rv.args.appendCustomType("GemmCount", 1, arg.type);
                    break;
                case CustomArgSemantic::InternalArgs:
                    rv.args.appendCustomType("InternalArgs", internalArg0, arg.type);
                    break;
                case CustomArgSemantic::InternalArgs1:
                    rv.args.appendCustomType("InternalArgs1", internalArg1, arg.type);
                    break;
                case CustomArgSemantic::TensileInternalArg0:
                    rv.args.appendCustomType("TensileInternalArg0", internalArg0, arg.type);
                    break;
                case CustomArgSemantic::TensileInternalArg1:
                    rv.args.appendCustomType("TensileInternalArg1", internalArg1, arg.type);
                    break;
                case CustomArgSemantic::NumWorkGroups:
                    rv.args.appendCustomType("NumWorkGroups", getNumWorkGroups(rv), arg.type);
                    break;

                // ---- DataParallel scheduling args ----
                case CustomArgSemantic::ItersPerTile:
                    TENSILE_ASSERT_EXC((launch.grid == 0 || sizeMapping.depthU != 0)
                                       && "custom kernel has no DepthU");
                    rv.args.template append<uint32_t>(
                        "ItersPerTile",
                        launch.grid > 0 ? static_cast<uint32_t>(std::max(
                                              size_t{1}, problem.getItersPerTile(sizeMapping)))
                                        : 0u);
                    break;
                case CustomArgSemantic::PersistentGrid:
                    rv.args.template append<uint32_t>("PersistentGrid", static_cast<uint32_t>(launch.grid));
                    break;
                // ---- Legacy/custom scheduling adapter ----
                case CustomArgSemantic::TotalIters:
                    rv.args.template append<uint32_t>("TotalIters", getStreamKArgsHelper<StreamK::WorkAssignment::StaticGrid>(streamK, hardware, problem, launch, tiles).totalIters);
                    break;
                // ---- Static StreamK ----
                case CustomArgSemantic::MagicNumberItersPerTile:
                    rv.args.template append<uint32_t>("MagicNumberItersPerTile", getStreamKArgsHelper<StreamK::WorkAssignment::StaticGrid>(streamK, hardware, problem, launch, tiles).magicNumber);
                    break;
                case CustomArgSemantic::MagicShiftItersPerTile:
                    rv.args.template append<uint32_t>("MagicShiftItersPerTile", getStreamKArgsHelper<StreamK::WorkAssignment::StaticGrid>(streamK, hardware, problem, launch, tiles).magicShift);
                    break;
                case CustomArgSemantic::SKItersPerWG:
                    rv.args.template append<uint32_t>("SKItersPerWG", getStreamKArgsHelper<StreamK::WorkAssignment::StaticGrid>(streamK, hardware, problem, launch, tiles).itersPerWG);
                    break;
                case CustomArgSemantic::SKGrid:
                    rv.args.template append<uint32_t>("SKGrid", static_cast<uint32_t>(launch.grid));
                    break;
                case CustomArgSemantic::SKTilesAndSplit:
                    rv.args.appendCustomType(toString(arg.semantic), getStreamKArgsHelper<StreamK::WorkAssignment::StaticGrid>(streamK, hardware, problem, launch, tiles).skTiles, arg.type);
                    break;
                // ---- Dynamic StreamK (work queue) ----
                case CustomArgSemantic::TotalItems:
                    rv.args.template append<uint32_t>("TotalItems", getStreamKArgsHelper<StreamK::WorkAssignment::DynamicWorkQueue>(streamK, hardware, problem, launch, tiles).totalItems);
                    break;
                case CustomArgSemantic::SKTiles:
                    rv.args.template append<uint32_t>("SKTiles", getStreamKArgsHelper<StreamK::WorkAssignment::DynamicWorkQueue>(streamK, hardware, problem, launch, tiles).tiles);
                    break;
                case CustomArgSemantic::SKSplit:
                    rv.args.template append<uint32_t>("SKSplit", getStreamKArgsHelper<StreamK::WorkAssignment::DynamicWorkQueue>(streamK, hardware, problem, launch, tiles).split);
                    break;
                case CustomArgSemantic::SKItersPerWI:
                    rv.args.template append<uint32_t>("SKItersPerWI", getStreamKArgsHelper<StreamK::WorkAssignment::DynamicWorkQueue>(streamK, hardware, problem, launch, tiles).itersPerWI);
                    break;
                // ---- Hybrid StreamK ----
                case CustomArgSemantic::HybridMagicNumberItersPerTileOrTotalItems:
                {
                    auto const& words          = getStreamKArgsHelper<StreamK::WorkAssignment::Hybrid>(streamK, hardware, problem, launch, tiles);
                    const auto* dynamicStreamk = std::get_if<StreamK::Dynamic::KernelArguments>(&words);
                    rv.args.template append<uint32_t>("HybridMagicNumberItersPerTileOrTotalItems", dynamicStreamk ? dynamicStreamk->totalItems : std::get<StreamK::Static::KernelArguments>(words).magicNumber);
                    break;
                }
                case CustomArgSemantic::HybridMagicShiftItersPerTileOrSKTiles:
                {
                    auto const& words          = getStreamKArgsHelper<StreamK::WorkAssignment::Hybrid>(streamK, hardware, problem, launch, tiles);
                    const auto* dynamicStreamk = std::get_if<StreamK::Dynamic::KernelArguments>(&words);
                    rv.args.template append<uint32_t>("HybridMagicShiftItersPerTileOrSKTiles", dynamicStreamk ? dynamicStreamk->tiles : std::get<StreamK::Static::KernelArguments>(words).magicShift);
                    break;
                }
                case CustomArgSemantic::HybridSKItersPerWGOrSKSplit:
                {
                    auto const& words          = getStreamKArgsHelper<StreamK::WorkAssignment::Hybrid>(streamK, hardware, problem, launch, tiles);
                    const auto* dynamicStreamk = std::get_if<StreamK::Dynamic::KernelArguments>(&words);
                    rv.args.template append<uint32_t>("HybridSKItersPerWGOrSKSplit", dynamicStreamk ? dynamicStreamk->split : std::get<StreamK::Static::KernelArguments>(words).itersPerWG);
                    break;
                }
                case CustomArgSemantic::HybridSKGridOrSKItersPerWI:
                {
                    auto const& words          = getStreamKArgsHelper<StreamK::WorkAssignment::Hybrid>(streamK, hardware, problem, launch, tiles);
                    const auto* dynamicStreamk = std::get_if<StreamK::Dynamic::KernelArguments>(&words);
                    rv.args.template append<uint32_t>("HybridSKGridOrSKItersPerWI", dynamicStreamk ? dynamicStreamk->itersPerWI : std::get<StreamK::Static::KernelArguments>(words).grid);
                    break;
                }
                case CustomArgSemantic::HybridSKTilesAndSplitOrSKGrid:
                {
                    auto const& words          = getStreamKArgsHelper<StreamK::WorkAssignment::Hybrid>(streamK, hardware, problem, launch, tiles);
                    const auto* dynamicStreamk = std::get_if<StreamK::Dynamic::KernelArguments>(&words);
                    rv.args.appendCustomType(toString(arg.semantic), dynamicStreamk ? dynamicStreamk->grid : std::get<StreamK::Static::KernelArguments>(words).skTiles, arg.type);
                    break;
                }
                // F >= 2: parallel, each tile split across F workgroups whose
                // partials a streamKReduce post kernel reduces into D; the grid
                // is F * NumTiles and every (tile, split) partial slot is
                // written. 1: each workgroup owns a whole tile and applies the
                // epilogue to D directly. 0: tree reduction through
                // AddressFlags, or no Stream-K.
                case CustomArgSemantic::SKSplitFactor:
                    rv.args.appendCustomType(toString(arg.semantic), skSplitFactor, arg.type);
                    break;
                case CustomArgSemantic::NumTiles:
                    rv.args.appendCustomType(toString(arg.semantic), numTiles, arg.type);
                    break;
                // The partials region starts at the workspace base.
                case CustomArgSemantic::WorkspaceOffsetPartials:
                    rv.args.appendCustomType(toString(arg.semantic), uint32_t(0), arg.type);
                    break;

                // ---- Packed batch dimension divisors ----
                // arg.index comes from the kernel's custom.config, so it is untrusted;
                // fall back to a dimension of 1 rather than indexing out of bounds.
                case CustomArgSemantic::MagicNumberSizeAlg1:
                case CustomArgSemantic::MagicShiftSizeAlg1:
                {
                    uint32_t dimSize = arg.index < problem.problemSizes().size()
                                           ? problem.problemSizes()[arg.index]
                                           : 1;
                    uint32_t magicShift;
                    uint32_t magicNum = magicNumberAlg1(dimSize, &magicShift);
                    rv.args.template append<uint32_t>(
                        toString(arg.semantic),
                        arg.semantic == CustomArgSemantic::MagicNumberSizeAlg1 ? magicNum
                                                                               : magicShift);
                    break;
                }
                case CustomArgSemantic::MagicNumberSizeAlg2:
                case CustomArgSemantic::MagicShiftSizeAlg2:
                {
                    uint32_t dimSize = arg.index < problem.problemSizes().size()
                                           ? problem.problemSizes()[arg.index]
                                           : 1;
                    uint32_t magicShift;
                    uint32_t magicNum = magicNumberAlg2(dimSize, &magicShift);
                    rv.args.template append<uint32_t>(
                        toString(arg.semantic),
                        arg.semantic == CustomArgSemantic::MagicNumberSizeAlg2 ? magicNum
                                                                               : magicShift);
                    break;
                }
                // ---- Epilogue control args ----
                case CustomArgSemantic::BiasType:
                    rv.args.template append<uint32_t>("BiasType", static_cast<uint32_t>(problem.bias().dataType()));
                    break;
                case CustomArgSemantic::StrideBias:
                {
                    TensorDescriptor const& bias = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
                    uint32_t strideBias = static_cast<uint32_t>(
                        problem.useBias() && bias.dimensions() ? bias.strides()[bias.dimensions() - 1] : 0);
                    rv.args.template append<uint32_t>("StrideBias", strideBias);
                    break;
                }
                case CustomArgSemantic::FactorDim:
                    rv.args.template append<uint32_t>("FactorDim", problem.getParams().factorDim());
                    break;
                case CustomArgSemantic::ActivationTypeArg:
                    rv.args.template append<uint32_t>("ActivationType",
                        static_cast<uint32_t>(problem.getParams().activationEnum()));
                    break;
                case CustomArgSemantic::ActivationArg:
                {
                    if(arg.index < inputs.activationArgs.size())
                        rv.args.appendCustomType("ActivationArg", inputs.activationArgs[arg.index], arg.type);
                    else
                        rv.args.template append<uint32_t>("ActivationArg", 0);
                    break;
                }
                case CustomArgSemantic::GSUSync:
                    rv.args.template append<uint32_t>("GSUSync", 0);
                    break;
                case CustomArgSemantic::ESMRuntimeSupported:
                {
                    int32_t esmRuntimeSupported = 0;
                    
                    hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
                    if(hipAMDGPU
                       && (hipAMDGPU->processor == AMDGPU::Processor::gfx1200
                           || hipAMDGPU->processor == AMDGPU::Processor::gfx1201))
                    {
#if HIP_VERSION >= HIP_VERSION_WITH_EXPERT_SCHEDULING_MODE
                        HIP_CHECK_EXC(hipDeviceGetAttribute(&esmRuntimeSupported,
                                                            hipDeviceAttributeExpertSchedMode,
                                                            hipAMDGPU->deviceId));
#endif
                    }
                    rv.args.template append<int32_t>("ESMRuntimeSupported", esmRuntimeSupported);
                    break;
                }
                case CustomArgSemantic::BatchOffsetD:
                    rv.args.template append<int64_t>("batchOffsetD", inputs.batchOffsetD);
                    break;
                case CustomArgSemantic::BatchOffsetC:
                    rv.args.template append<int64_t>("batchOffsetC", inputs.batchOffsetC);
                    break;
                case CustomArgSemantic::BatchOffsetA:
                    rv.args.template append<int64_t>("batchOffsetA", inputs.batchOffsetA);
                    break;
                case CustomArgSemantic::BatchOffsetB:
                    rv.args.template append<int64_t>("batchOffsetB", inputs.batchOffsetB);
                    break;
                case CustomArgSemantic::FusedA2ASegment:
                {
                    if(problemType.fusedA2A == FusedA2A::A2AGemm && problem.a2aStagingKeep())
                        throw std::runtime_error(
                            "[fused-a2a] A2AGemm staging-keep requires a generated kernel");
                    checkFusedA2ABufAligned(
                        problemType.fusedA2A, inputs.fusedA2APeers, inputs.fusedA2AMyRank);
                    checkFusedA2AGsu(problemType.fusedA2A, gsu);
                    AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
                    appendFusedSegment(
                        rv.args,
                        inputs.fusedA2APeers,
                        inputs.fusedA2ACounter,
                        inputs.fusedA2AMyRank,
                        problem.world(),
                        inputs.fusedA2ADrain,
                        static_cast<uint32_t>(problem.fusedA2AExtent()),
                        static_cast<uint32_t>(pAMDGPU ? pAMDGPU->computeUnitCount : 0));
                    break;
                }
                // ---- Random seed args ----
                case CustomArgSemantic::RNDSeed:
                {
                    std::random_device                      rd;
                    std::mt19937                            gen(rd());
                    std::uniform_int_distribution<uint32_t> distribution(0, 0xFFFFFFFF);
                    rv.args.template append<uint32_t>("RNDSeed", distribution(gen));
                    break;
                }

                // rocRoller workgroup mapping. libdivide branchfree magics of
                // the WGM integer, numTilesN, the tail, and the main block,
                // plus the two signed quotients. Not Tensile's magicNumberAlg1/2().
                case CustomArgSemantic::RR_WorkgroupMapping:
                    rv.args.appendCustomType("RR_WorkgroupMapping", wgmKernarg().workgroupMapping, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicMultipleWgm:
                    rv.args.appendCustomType("RR_MagicMultipleWgm", wgmKernarg().magicMultipleWgm, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicShiftAndSignWgm:
                    rv.args.appendCustomType("RR_MagicShiftAndSignWgm", wgmKernarg().magicShiftAndSignWgm, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicMultipleNumTilesN:
                    rv.args.appendCustomType("RR_MagicMultipleNumTilesN", wgmKernarg().magicMultipleNumTilesN, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicShiftAndSignNumTilesN:
                    rv.args.appendCustomType("RR_MagicShiftAndSignNumTilesN", wgmKernarg().magicShiftAndSignNumTilesN, arg.type);
                    break;
                case CustomArgSemantic::RR_QuotientTilesMByWgm:
                    rv.args.appendCustomType("RR_QuotientTilesMByWgm", wgmKernarg().quotientTilesMByWgm, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicMultipleWgmTail:
                    rv.args.appendCustomType("RR_MagicMultipleWgmTail", wgmKernarg().magicMultipleWgmTail, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicShiftAndSignWgmTail:
                    rv.args.appendCustomType("RR_MagicShiftAndSignWgmTail", wgmKernarg().magicShiftAndSignWgmTail, arg.type);
                    break;
                case CustomArgSemantic::RR_QuotientTilesByBlock:
                    rv.args.appendCustomType("RR_QuotientTilesByBlock", wgmKernarg().quotientTilesByBlock, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicMultipleWgmMainBlock:
                    rv.args.appendCustomType("RR_MagicMultipleWgmMainBlock", wgmKernarg().magicMultipleWgmMainBlock, arg.type);
                    break;
                case CustomArgSemantic::RR_MagicShiftAndSignWgmMainBlock:
                    rv.args.appendCustomType("RR_MagicShiftAndSignWgmMainBlock", wgmKernarg().magicShiftAndSignWgmMainBlock, arg.type);
                    break;
                // ceil(size / tile) as int64. A 32-bit declaration would truncate.
                case CustomArgSemantic::RR_NumTilesM:
                    if(arg.type != CustomArgType::int64)
                        throw std::runtime_error("RR_NumTilesM needs an int64 kernel argument");
                    rv.args.appendCustomType("RR_NumTilesM", wgmKernarg().numTilesM, arg.type);
                    break;
                case CustomArgSemantic::RR_NumTilesN:
                    if(arg.type != CustomArgType::int64)
                        throw std::runtime_error("RR_NumTilesN needs an int64 kernel argument");
                    rv.args.appendCustomType("RR_NumTilesN", wgmKernarg().numTilesN, arg.type);
                    break;

                // rocRoller Stream-K. The work decomposition is hoisted into
                // kernargs; see RocRollerStreamKKernargs.hpp.
                case CustomArgSemantic::RR_SKNumTilesN:
                    rv.args.appendCustomType("RR_SKNumTilesN", skKernarg().numTilesN, arg.type);
                    break;
                case CustomArgSemantic::RR_SKNumWGs:
                    rv.args.appendCustomType("RR_SKNumWGs", skKernarg().numWGs, arg.type);
                    break;
                case CustomArgSemantic::RR_SKNumSKTiles:
                    rv.args.appendCustomType("RR_SKNumSKTiles", skKernarg().numSKTiles, arg.type);
                    break;
                case CustomArgSemantic::RR_SKNumSKTilesPerWG:
                    rv.args.appendCustomType("RR_SKNumSKTilesPerWG", skKernarg().numSKTilesPerWG, arg.type);
                    break;
                case CustomArgSemantic::RR_SKNumDPTiles:
                    rv.args.appendCustomType("RR_SKNumDPTiles", skKernarg().numDPTiles, arg.type);
                    break;
                case CustomArgSemantic::RR_SKNumDPTilesPerWG:
                    rv.args.appendCustomType("RR_SKNumDPTilesPerWG", skKernarg().numDPTilesPerWG, arg.type);
                    break;
                case CustomArgSemantic::RR_SKMagicMultipleIters:
                    rv.args.appendCustomType("RR_SKMagicMultipleIters", skKernarg().magicMultipleIters, arg.type);
                    break;
                case CustomArgSemantic::RR_SKMagicShiftsIters:
                    rv.args.appendCustomType("RR_SKMagicShiftsIters", skKernarg().magicShiftsIters, arg.type);
                    break;
                case CustomArgSemantic::RR_SKMagicMultipleNumTilesN:
                    rv.args.appendCustomType("RR_SKMagicMultipleNumTilesN", skKernarg().magicMultipleNumTilesN, arg.type);
                    break;
                case CustomArgSemantic::RR_SKMagicShiftsNumTilesN:
                    rv.args.appendCustomType("RR_SKMagicShiftsNumTilesN", skKernarg().magicShiftsNumTilesN, arg.type);
                    break;
                default:
                    throw std::runtime_error(concatenate("Invalid kernel argument type: ", arg));
            }

            if(arg.padding > 0)
                rv.args.appendPadding(arg.padding);
        }
    }

    template <bool T_Debug>
    KernelInvocation
        ContractionSolution::generateCustomCall(Problem const&                  problem,
                                                ContractionInputs const&        inputs,
                                                Hardware const&                 hardware,
                                                PersistentLaunchSettings const& launch,
                                                GSUSettings const&              gsuSettings,
                                                std::vector<KernelInvocation>*  postCalls) const
    {
        validatePersistentLoopArgsVersion();
        if(usesStreamKSpatialCluster())
            throw std::runtime_error("StreamK scheduling ABI 2 requires generated argument packing");
        KernelInvocation rv;
        rv.isSingleCall = true;
        rv.args = KernelArguments(T_Debug);
        rv.args.reserve(1024, 128);
        rv.kernelName = kernelName;

        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
        assert(pAMDGPU);

        if(customKernel.threads.x == 0 || customKernel.macrotile.x == 0)
            throw std::runtime_error(
                concatenate("Solution ", kernelName, " has uninitialized customKernel metadata"));

        auto const     schedule = customCallSchedule(problem, hardware, gsuSettings);
        auto const&    tiles    = schedule.tiles;
        const uint32_t gsu      = schedule.gsu;

        if constexpr(T_Debug)
        {
            std::cout << "Wavefront size: " << pAMDGPU->wavefrontSize << std::endl;
            std::cout << "Threads: " << customKernel.threads.x << ", " << customKernel.threads.y << ", " << customKernel.threads.z << std::endl;
            std::cout << "Macrotile: " << customKernel.macrotile.x << ", " << customKernel.macrotile.y << ", " << customKernel.macrotile.z << std::endl;
            std::cout << "Tiles: " << tiles.x << ", " << tiles.y << ", " << tiles.z << std::endl;
        }

        // A split-K kernel reduces into D only once every GSU slice of a tile has
        // arrived, so a grid sized from tile counts alone would return success with
        // D unwritten. GSU and persistent grids account for the split themselves.
        auto tileCountOnly = [](CustomGridSize size) {
            switch(size)
            {
            case CustomGridSize::One:
            case CustomGridSize::TilesX:
            case CustomGridSize::TilesY:
            case CustomGridSize::Batch:
            case CustomGridSize::TilesXY:
            case CustomGridSize::TilesXYBatch:
                return true;
            default:
                return false;
            }
        };
        if(gsu > 1 && tileCountOnly(customKernel.grid.x) && tileCountOnly(customKernel.grid.y)
           && tileCountOnly(customKernel.grid.z))
            throw std::runtime_error(concatenate("Solution ",
                                                 kernelName,
                                                 " runs with GSU ",
                                                 gsu,
                                                 " but its custom-kernel grid [",
                                                 customKernel.grid.x,
                                                 ", ",
                                                 customKernel.grid.y,
                                                 ", ",
                                                 customKernel.grid.z,
                                                 "] launches one GSU slice per tile"));

        customCallGrid(rv,
                       customKernel.threads,
                       customKernel.grid,
                       /*bands*/ 0,
                       customKernel.args,
                       problem,
                       schedule,
                       launch);

        if constexpr(T_Debug)
        {
            std::cout << "Num work groups: " << rv.numWorkGroups.x << ", " << rv.numWorkGroups.y << ", " << rv.numWorkGroups.z << std::endl;
        }

        rv.clusterDim = sizeMapping.clusterDim;

        // The HIP driver rejects a cluster launch whose grid is not divisible by
        // clusterDim, so round a non-persistent grid up as generateSingleCall
        // does. The kernel exits on the padded work-groups.
        if((rv.clusterDim.x > 1 || rv.clusterDim.y > 1) && !sizeMapping.isPersistent())
        {
            rv.numWorkGroups.x = RoundUpToMultiple(rv.numWorkGroups.x, rv.clusterDim.x);
            rv.numWorkGroups.y = RoundUpToMultiple(rv.numWorkGroups.y, rv.clusterDim.y);
            rv.numWorkItems.x  = rv.workGroupSize.x * rv.numWorkGroups.x;
            rv.numWorkItems.y  = rv.workGroupSize.y * rv.numWorkGroups.y;
        }

        rv.sharedMemBytes = 0;

        packCustomArgs<T_Debug>(rv, customKernel.args, problem, inputs, hardware, launch, schedule);

        rv.codeObjectFile = codeObjectFilename.load();

        for(auto const& post : customKernel.postKernels)
        {
            // A streamKReduce kernel runs only when the main kernel wrote partials.
            if(postCalls == nullptr || post.kind != CustomPostKernelKind::StreamKReduce
               || launch.reduction != origami::reduction_t::parallel)
                continue;
            KernelInvocation call;
            call.kernelName     = post.name;
            call.codeObjectFile = rv.codeObjectFile;
            call.args           = KernelArguments(T_Debug);
            call.args.reserve(1024, 128);
            customCallGrid(
                call, post.threads, post.grid, post.bands, post.args, problem, schedule, launch);
            packCustomArgs<T_Debug>(call, post.args, problem, inputs, hardware, launch, schedule);
            postCalls->push_back(std::move(call));
        }
        return rv;
    }

    template <typename KA>
    void ContractionSolution::calculateSingleCallWorkGroupItems(
        std::vector<Problem> const& problems,
        const TensileLite::dim3&    workGroupSize,
        TensileLite::dim3&          numWorkGroups,
        TensileLite::dim3&          numWorkItems,
        KA&                         h_args,
        uint32_t                    autoGsuVal) const
    {

        uint32_t wgLeft  = 0;
        uint32_t wgRight = 0;

        for(int idx = 0; idx < problems.size(); idx++)
        {
            if constexpr(!std::is_same<KA, KernelArgumentsCounter>::value)
            {
                auto problem = problems[idx];

                numWorkGroups.x = 1;
                numWorkGroups.y = 1;
                numWorkGroups.z = 1;

                for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
                {
                    numWorkGroups.x *= problem.freeSizeA(i);
                }

                for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
                {
                    numWorkGroups.y *= problem.freeSizeB(i);
                }

                for(size_t i = 0; i < problem.batchIndices().size(); i++)
                {
                    if(sizeMapping.packBatchDims & 0x1)
                        numWorkGroups.x *= problem.batchSize(i);
                    if(sizeMapping.packBatchDims & 0x2)
                        numWorkGroups.y *= problem.batchSize(i);
                    if(!sizeMapping.packBatchDims)
                        numWorkGroups.z *= problem.batchSize(i);
                }

                if(problem.transposeC01())
                    std::swap(numWorkGroups.x, numWorkGroups.y);

                numWorkGroups.x = CeilDivide(numWorkGroups.x, sizeMapping.macroTile.x);
                numWorkGroups.y = CeilDivide(numWorkGroups.y, sizeMapping.macroTile.y);

                uint32_t gsu
                    = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal;
                if(gsu > 0)
                    numWorkGroups.y *= gsu;

                numWorkItems.x += (workGroupSize.x * numWorkGroups.x * workGroupSize.y
                                   * numWorkGroups.y * workGroupSize.z * numWorkGroups.z);

                if constexpr(std::is_same<KA, KernelArguments>::value)
                {
                    wgRight = numWorkItems.x / workGroupSize.x / workGroupSize.y / workGroupSize.z;
                    h_args.template append<uint32_t>("wgTable", wgLeft);
                    wgLeft = wgRight;
                }
            }
            else
            {
                if constexpr(!std::is_same<KA, int>::value)
                    h_args.template append<uint32_t>("wgTable", 0);
            }
        }
    }

    template <bool T_Debug, typename KA>
    KernelInvocation ContractionSolution::generateSingleCallGroupedGemm(
        std::vector<ContractionSolution::Problem> const& problems,
        ContractionSolution::GroupedInputs const&        inputs,
        Hardware const&                                  hardware,
        KA&                                              h_args,
        void const*                                      userArgs) const
    {
        if(!deviceScalarAlphaSupported(problems))
            throw std::runtime_error("Grouped device scalar alpha requires a capable kernel and "
                                     "one mode for the whole group.");
        KernelInvocation rv;
        rv.isSingleCall = true;

        if constexpr(!std::is_same<KA, KernelArgumentsCounter>::value)
        {
            rv.kernelName = kernelName;

            rv.args = KernelArguments(T_Debug);

            rv.workGroupSize.x = sizeMapping.workGroupSize.x * sizeMapping.workGroupSize.y
                                 * sizeMapping.workGroupSize.z;
            rv.workGroupSize.y = 1;
            rv.workGroupSize.z = 1;

            rv.numWorkItems.x = 0;
            rv.numWorkItems.y = 1;
            rv.numWorkItems.z = 1;

            rv.sharedMemBytes = 0;
        }
        auto autoGsuVal = calculateAutoGSU(problems[0], &hardware);
        calculateSingleCallWorkGroupItems(
            problems, rv.workGroupSize, rv.numWorkGroups, rv.numWorkItems, h_args, autoGsuVal);

        uint32_t workspaceOffsetInByte
            = this->requiredHostWorkspaceSizePerProblem * problems.size();
        if constexpr(!std::is_same<KA, int>::value)
        {
            for(int idx = 0; idx < problems.size(); idx++)
            {
                auto            problem = problems[idx];
                StreamKSettings sk;
                // Grouped gemm currently not supported in SK
                // But this code path is run to calculate to determine if solution is supported
                // Set SK grid to 1 for now to avoid 0 division
                sk.grid = 1;
                // Grouped GEMM does not resolve accumulation per launch (see the
                // checkUniformSummationOrder call in the grouped path).
                singleCallArgs<T_Debug, false>(problem,
                                               inputs.grouped[idx],
                                               workspaceOffsetInByte,
                                               &hardware,
                                               rv.numWorkGroups,
                                               rv.numWorkGroups,
                                               h_args,
                                               sk,
                                               sizeMapping.globalAccumulation);

                if(sizeMapping.globalAccumulation == 3 || sizeMapping.adaptiveGemmGSUA == 1) // MBSK or MB with AdaptiveGemmGSUA
                {
                    h_args.template append<void const*>("dstD", inputs.grouped[idx].d);
                    // MBSK: synchronizer address, MB: null address
                    h_args.template append<void const*>("Synchronizer",
                                                        sizeMapping.globalAccumulation == 3
                                                        ? inputs.grouped[idx].Synchronizer
                                                        : NULL);
                    h_args.template append<uint32_t>("GSUSync", 0);
                }

                if constexpr(std::is_same<KA, KernelArguments>::value)
                    workspaceOffsetInByte += requiredWorkspaceSize(problem, hardware);
            }
        }

        if constexpr(!std::is_same<KA, KernelArgumentsCounter>::value)
        {
            auto [autoWGM, autoWGMXCC, autoWGMXCCCHUNK, autoWGMXCCSPLITK]
                = calculateAutoWGM(problems[0], &hardware, 0);
            auto [autoStaggerUMapping, autoStaggerU, autoStaggerUStrideShift]
                = calculateGroupedAutoStaggerU(problems, &hardware, autoWGM);
            AdaptiveGemmNTAB ntab = calculateAdaptiveGemmNTAB(problems[0], &hardware);

            if(internalArgsSupport.useUniversalArgs)
            {
                KERNELARGTYPE argType = KERNELARGTYPE::HBM;
                if(userArgs != nullptr)
                {
                    argType = KERNELARGTYPE::USERARGS;
                }
                kernelArgs<T_Debug, false>(problems.size(),
                                           (uint32_t)argType,
                                           rv.args,
                                           getNumWorkGroups(rv),
                                           &hardware,
                                           problems[0].getParams(),
                                           autoWGM,
                                           autoWGMXCC,
                                           autoWGMXCCCHUNK,
                                           autoWGMXCCSPLITK,
                                           autoStaggerUMapping,
                                           autoStaggerU,
                                           autoStaggerUStrideShift,
                                           autoGsuVal,
                                           ntab);
                // For user input
                if(argType == KERNELARGTYPE::USERARGS)
                {
                    rv.args.append<void const*>("DeviceUserArguments", userArgs);
                }
                else
                {
                    rv.args.append<void const*>("argsPtr", (void*)inputs.ws);
                }
            }
            else
            {
                rv.args.append<uint32_t>("gemm_count", problems.size());
                // For user input
                rv.args.append<void const*>("DeviceUserArguments", userArgs);
                rv.args.append<void const*>("argsPtr", (void*)inputs.ws);
                rv.args.append<uint32_t>("numWorkGroups",
                                         rv.numWorkItems.x / rv.workGroupSize.x / rv.workGroupSize.y
                                             / rv.workGroupSize.z);
                kernelArgs<T_Debug, true>(0,
                                          (uint32_t)KERNELARGTYPE::NORMAL,
                                          rv.args,
                                          0,
                                          &hardware,
                                          problems[0].getParams(),
                                          autoWGM,
                                          autoWGMXCC,
                                          autoWGMXCCCHUNK,
                                          autoWGMXCCSPLITK,
                                          autoStaggerUMapping,
                                          autoStaggerU,
                                          autoStaggerUStrideShift,
                                          autoGsuVal,
                                          ntab);
            }

            rv.args.append<void const*>("Synchronizer", (void*)inputs.grouped[0].Synchronizer);
            rv.args.append<void const*>(
                "Workspace",
                (uint8_t*)inputs.ws + this->requiredHostWorkspaceSizePerProblem * problems.size());
            rv.codeObjectFile = codeObjectFilename.load();
        }

        return rv;
    }

    template <bool T_Debug>
    KernelInvocation
        ContractionSolution::generateBetaOnlyCall(Problem const&           problem,
                                                  ContractionInputs const& inputs) const
    {
        TensorDescriptor const& c               = problem.c();
        TensorDescriptor const& d               = problem.d();
        bool                    enableFactorDim = false;

        KernelInvocation rv;

        rv.args = KernelArguments(T_Debug);

        rv.args.reserve(512, 64);

        rv.kernelName = betaOnlyKernelName(problem);

        rv.workGroupSize.x = 256;
        rv.workGroupSize.y = 1;
        rv.workGroupSize.z = 1;

        size_t wiX = 1;
        size_t wiY = 1;
        size_t wiZ = 1;
        for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
            wiX *= problem.freeSizeA(i);
        for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
            wiY *= problem.freeSizeB(i);
        for(size_t i = 0; i < problem.batchIndices().size(); i++)
            wiZ *= problem.batchSize(i);

        rv.numWorkGroups.x = CeilDivide(wiX * wiY * wiZ, rv.workGroupSize.x);
        rv.numWorkGroups.y = 1;
        rv.numWorkGroups.z = 1;

        rv.numWorkItems.x = rv.workGroupSize.x * rv.numWorkGroups.x;
        rv.numWorkItems.y = rv.workGroupSize.y * rv.numWorkGroups.y;
        rv.numWorkItems.z = rv.workGroupSize.z * rv.numWorkGroups.z;

        if(sizeMapping.globalAccumulation)
            rv.args.append<void*>("WS", inputs.ws);
        else if(problemType.stridedBatched)
            rv.args.append<void*>("D", inputs.d);
        else
            rv.args.append<void const* const*>("batchD", inputs.batchD);

        if(problemType.stridedBatched)
            rv.args.append<void const*>("C", inputs.c);
        else
            rv.args.append<void const* const*>("batchC", inputs.batchC);

        if(problemType.useBias && sizeMapping.globalAccumulation == 0 && (!problemType.useGradient))
        {
            if(problemType.stridedBatched)
                rv.args.append<void const*>("bias", inputs.bias);
            else
                rv.args.append<void const* const*>("batchBias", inputs.batchBias);
            if(problemType.useBias == 3)
                enableFactorDim = true;
        }
        if((!problemType.useScaleAB.empty()) && sizeMapping.globalAccumulation == 0)
        {
            rv.args.append<void const*>("scaleA", inputs.scaleA);
            rv.args.append<void const*>("scaleB", inputs.scaleB);
        }
        if(problemType.useScaleCD && sizeMapping.globalAccumulation == 0)
        {
            rv.args.append<void const*>("scaleC", inputs.scaleC);
            rv.args.append<void const*>("scaleD", inputs.scaleD);
        }
        if(problemType.useScaleAlphaVec && sizeMapping.globalAccumulation == 0)
        {
            rv.args.append<void const*>("scaleAlphaVec", inputs.scaleAlphaVec);
            if(scaleAlphaVectorMode(problemType.useScaleAlphaVec) == 3)
                enableFactorDim = true;
        }

        if(sizeMapping.globalAccumulation)
        {
            size_t stride = d.sizes()[0];
            for(size_t i = 1; i < d.dimensions(); i++)
            {
                rv.args.append<uint32_t>(concatenate_if<T_Debug>("strideW", i),
                                         d.sizes()[i] == 1 ? 0 : stride);
                stride *= d.sizes()[i];
            }
        }
        else
        {
            for(size_t i = 1; i < d.dimensions(); i++)
                rv.args.append<uint32_t>(concatenate_if<T_Debug>("strideD", i),
                                         d.sizes()[i] == 1 ? 0 : d.strides()[i]);
        }

        for(size_t i = 1; i < c.dimensions(); i++)
            rv.args.append<uint32_t>(concatenate_if<T_Debug>("strideC", i),
                                     c.sizes()[i] == 1 ? 0 : c.strides()[i]);

        if(problemType.useBias && sizeMapping.globalAccumulation == 0 && (!problemType.useGradient))
        {
            TensorDescriptor const& bias = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
            rv.args.append<uint32_t>(
                "strideBias",
                problem.useBias() && bias.dimensions() ? bias.strides()[bias.dimensions() - 1] : 0);
        }

        if(enableFactorDim)
            rv.args.template append<uint32_t>("factorDim",
                                              (uint32_t)problem.getParams().factorDim());

        int idx = 0;
        for(auto size : problem.d().sizes())
        {
            rv.args.append<uint32_t>(concatenate_if<T_Debug>("size_", idx), size);
            idx++;
        }

        rv.args.append("beta", inputs.beta, problem.betaType());

        if(problemType.useGateResidual)
        {
            if(problemType.stridedBatched)
                rv.args.template append<void const*>("gateResidual", inputs.gateResidual);
            else
                rv.args.template append<void const* const*>("batchGateResidual",
                                                         inputs.batchGateResidual);
            bool hasGate = problem.useGateResidual();
            rv.args.template append<uint32_t>(
                "gate_type",
                static_cast<uint32_t>(
                    hasGate ? problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL).dataType()
                            : problemType.gateResidualDataTypeWhiteList.at(0)));

            TensorDescriptor const& gate
                = problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL);
            for(size_t i = 1; i < d.dimensions(); i++)
                rv.args.template append<uint32_t>(concatenate_if<T_Debug>("strideGate", i),
                                               hasGate ? gate.strides()[i] : 0);
        }
        //Pass along code object dependency
        rv.codeObjectFile = codeObjectFilename.load();
        rv.isHelperKernel = true;

        return rv;
    }

    template <bool T_Debug>
    KernelInvocation ContractionSolution::generateBetaOnlyCallGroupedGemm(
        std::vector<ContractionSolution::Problem> const& problems,
        ContractionSolution::GroupedInputs const&        inputs) const
    {
        KernelInvocation rv;

        rv.args = KernelArguments(T_Debug);

        rv.args.reserve(512, 64);

        rv.kernelName = betaOnlyKernelName(problems[0]);

        rv.workGroupSize.x = 256;
        rv.workGroupSize.y = 1;
        rv.workGroupSize.z = 1;

        rv.codeObjectFile = codeObjectFilename.load();
        rv.isHelperKernel = true;

        return rv;
    }

    std::string ContractionSolution::betaOnlyKernelName(Problem const& problem) const
    {
        std::string name = concatenate(
            "C", problem.cNames(), "_", DataTypeInfo::Get(problem.d().dataType()).abbrev);

        if(problemType.groupedGemm)
        {
            name += "_GG";
        }
        else if(!problemType.stridedBatched)
        {
            name += "_GB";
        }

        int factorDim = 0;
        if(sizeMapping.globalAccumulation == 0)
        {
            if(!problemType.useGradient)
                factorDim = scaleAlphaVectorMode(problemType.useScaleAlphaVec) | problemType.useBias;
            else
                factorDim = scaleAlphaVectorMode(problemType.useScaleAlphaVec);
        }
        if(problemType.useBias && sizeMapping.globalAccumulation == 0 && (!problemType.useGradient))
        {
            auto s = rocisa::TypeAbbrev(problem.bias().dataType());
            name += ("_Bias" + s);
        }
        if(factorDim == 2)
            name += "_FDN";
        else if(factorDim == 3)
            name += "_FDMN";

        if(sizeMapping.globalAccumulation)
        {
            name += "_GA";
        }
        if(problemType.useGateResidual)
        {
            name += ("_GateR");
        }
        return name;
    }

    template <bool T_Debug, typename KA>
    void ContractionSolution::outputConversionCallArgs(ContractionSolution::Problem const& problem,
                                                       ContractionInputs const&            inputs,
                                                       uint32_t const&        workspaceOffsetInByte,
                                                       KA&                    args,
                                                       PersistentLaunchSettings const& sk,
                                                       uint32_t               autoGsuVal,
                                                       size_t                 resolvedGlobalAccumulation,
                                                       uint32_t               additionalPaddingPerBatchGeneralBatch) const
    {
        TensorDescriptor const& c = problem.c();
        TensorDescriptor const& d = problem.d();
        TensorDescriptor const& e = problem.tensor(ContractionProblemGemm::TENSOR::E);
        bool const pointerArrayBatch
            = problem.batchMode() == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY;

        if(problemType.useE)
        {
            if(problemType.stridedBatched)
                args.template append<void*>("E", inputs.e);
            else
                args.template append<void const* const*>("batchE", 0);
        }

        if(problemType.stridedBatched)
            args.template append<void*>(
                "D",
                pointerArrayBatch && inputs.batchD
                    ? const_cast<void*>(static_cast<void const*>(inputs.batchD))
                    : inputs.d);
        else
            args.template append<void const* const*>("batchD", inputs.batchD);

        args.template append<void*>("WS", (uint8_t*)inputs.ws + workspaceOffsetInByte);

        if(problemType.stridedBatched)
            args.template append<void const*>(
                "C",
                pointerArrayBatch && inputs.batchC
                    ? static_cast<void const*>(inputs.batchC)
                    : inputs.c);
        else
            args.template append<void const* const*>("batchC", inputs.batchC);

        bool useBias = false;
        if(problemType.useBias)
        {
            if(!problemType.useGradient)
            {
                if(problemType.stridedBatched)
                    args.template append<void const*>("bias", inputs.bias);
                else
                    args.template append<void const* const*>("batchBias", inputs.batchBias);
                useBias = true;
            }
            else
            {
                for(auto it : problemType.biasSrcWhiteList)
                {
                    if(it == ContractionProblemGemm::TENSOR::A
                       || it == ContractionProblemGemm::TENSOR::B)
                    {
                        if(problemType.stridedBatched)
                            args.template append<void*>("bias", const_cast<void*>(inputs.bias));
                        else
                            args.template append<void**>("batchBias",
                                                         const_cast<void**>(inputs.batchBias));
                        useBias = true;
                        break;
                    }
                }
            }
        }

        if(!problemType.useScaleAB.empty()) // GSU dep
        {
            auto scaleA = inputs.scaleA;
            auto scaleB = inputs.scaleB;
            if(problemType.useScaleAB == "Scalar")
            {
                // Only Half-to-Float8 narrowing consumes the Scalar scale in
                // the main kernel. Null selects unit scale in conversion;
                // other conversions still need their original scales here.
                auto preScaledBeforeNarrowing
                    = [](rocisa::DataType storage, rocisa::DataType compute) {
                          return storage == rocisa::DataType::Half
                                 && (compute == rocisa::DataType::Float8
                                     || compute == rocisa::DataType::BFloat8
                                     || compute == rocisa::DataType::Float8_fnuz
                                     || compute == rocisa::DataType::BFloat8_fnuz);
                      };
                if(preScaledBeforeNarrowing(problem.a().dataType(), problem.computeInputTypeA()))
                    scaleA = nullptr;
                if(preScaledBeforeNarrowing(problem.b().dataType(), problem.computeInputTypeB()))
                    scaleB = nullptr;
            }
            args.template append<void const*>("scaleA", scaleA);
            args.template append<void const*>("scaleB", scaleB);
        }
        if(problemType.useScaleCD) // GSU dep
        {
            args.template append<void const*>("scaleC", inputs.scaleC);
            args.template append<void const*>("scaleD", inputs.scaleD);
        }
        if(problemType.useScaleAlphaVec) // GSU dep
        {
            args.template append<void const*>("scaleAlphaVec", inputs.scaleAlphaVec);
        }

        if(problemType.useGateResidual)
            args.template append<void const*>("gateResidual", inputs.gateResidual);

        // In MultipleBuffer the GEMM kernel writes unscaled partials and this
        // kernel applies alpha and beta*C, so it needs the real values. The mode
        // is the resolved one: AdaptiveGemmGSUA can pick it per launch.
        if(resolvedGlobalAccumulation == 2 || sizeMapping.isStreamK())
            args.append("alpha", inputs.alpha, problem.alphaType());
        else
            args.append("alpha", 1.0f, problem.betaType());

        if((resolvedGlobalAccumulation == 2 || sizeMapping.isStreamK()) and problemType.useBeta)
            args.append("beta", inputs.beta, problem.betaType());
        else
            args.append("beta", 0.0f, problem.betaType());

        if(scaleAlphaSupportsDeviceScalar(problemType.useScaleAlphaVec))
            args.template append<uint32_t>(
                "deviceScalarAlpha", problem.getParams().deviceScalarAlpha() ? 1u : 0u);

        if((problemType.activationType != ActivationType::None) && sizeMapping.activationFused)
        {
            appendActivationArgs(args,
                                 inputs.activationArgs,
                                 problemType.activationComputeDataType,
                                 problemType.activationArgLength,
                                 /*packHalf=*/false);
            if(problemType.activationType == ActivationType::All
               || problemType.activationType == ActivationType::Hipblaslt_all)
            {
                args.template append<uint32_t>(
                    "activationType", static_cast<uint32_t>(problem.getParams().activationEnum()));
            }
        }

        if(problemType.useE)
            for(size_t i = 1; i < e.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideE", i),
                                               e.strides()[i]);

        for(size_t i = 1; i < d.dimensions(); i++)
            args.template append<uint32_t>(concatenate_if<T_Debug>("strideD", i), d.strides()[i]);

        uint32_t wsStride = d.sizes()[0];
        for(size_t i = 1; i < d.dimensions(); i++)
        {
            args.template append<uint32_t>(concatenate_if<T_Debug>("strideW", i), wsStride);
            wsStride *= d.sizes()[i];
        }

        for(size_t i = 1; i < c.dimensions(); i++)
            args.template append<uint32_t>(concatenate_if<T_Debug>("strideC", i), c.strides()[i]);

        if(problemType.useGateResidual)
        {
            TensorDescriptor const& gate
                = problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL);
            bool hasGate = problem.useGateResidual();
            for(size_t i = 1; i < c.dimensions(); i++)
                args.template append<uint32_t>(concatenate_if<T_Debug>("strideGate", i),
                                               hasGate ? gate.strides()[i] : 0);
        }

        if(useBias)
        {
            TensorDescriptor const& bias = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
            args.template append<uint32_t>(
                "strideBias",
                problem.useBias() && bias.dimensions() ? bias.strides()[bias.dimensions() - 1] : 0);
        }

        int i = 0;
        for(auto size : problem.d().sizes())
        {
            args.template append<uint32_t>(concatenate_if<T_Debug>("size_", i), size);
            i++;
        }
        uint32_t gsu
            = sizeMapping.globalAccumulation == 1
                  ? 1
                  : (problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal);

        if(sizeMapping.isStreamK())
        {
            auto tiles = problem.getNumTiles(sizeMapping, 1);
            // Cluster grids count logical workers, each producing several tiles.
            if(usesStreamKSpatialCluster())
                gsu = sk.clusterSchedule.parallelSplits;
            else if(tiles > 0)
                gsu = static_cast<uint32_t>(streamKParallelSplit(sk, tiles));
        }

        args.template append<uint32_t>(concatenate_if<T_Debug>("gsu"), gsu);
        // Added the extra check for useScaleAlphaVec with value 3 to match the condition in KernelWriterConversion.py for expecting
        // argument in the kernel side.
        if((useBias && problemType.useBias == 3)
           || scaleAlphaVectorMode(problemType.useScaleAlphaVec) == 3)
        {
            args.template append<uint32_t>("factorDim", (uint32_t)problem.getParams().factorDim());
        }
        // Adding the batchmode kernel argument for post GSU kernel to determine
        // how to index the batch dimension in Strided Batch versus General Batched.
        if(problemType.groupedGemm == false
           && (customKernel.name.empty() || customKernel.generated))
        {
            ContractionProblemGemm::BATCHMODE batchMode = problem.batchMode();
            args.template append<uint32_t>("batchMode", static_cast<uint32_t>(batchMode));
            args.template append<uint32_t>("additionalPaddingPerBatch", additionalPaddingPerBatchGeneralBatch);

            // The HIP-compiled conversion kernel lays out these int64_t params on
            // 8-byte-aligned kernarg slots. Match that alignment on the host so the
            // bytes line up; a bare append() leaves them 4-byte-shifted when the
            // preceding args don't end on an 8-byte boundary (e.g. the non-HAS
            // variant), causing the kernel to read the neighboring offset into the
            // high dword of the address and fault.
            args.template appendAligned<int64_t>("batchOffsetD", inputs.batchOffsetD);
            args.template appendAligned<int64_t>("batchOffsetC", inputs.batchOffsetC);
        }

    }

    template <bool T_Debug>
    KernelInvocation
        ContractionSolution::generateOutputConversionCall(Problem const&           problem,
                                                          ContractionInputs const& inputs,
                                                          PersistentLaunchSettings const&   sk,
                                                          uint32_t                 autoGsuVal,
                                                          size_t resolvedGlobalAccumulation) const
    {
        KernelInvocation rv;

        rv.args = KernelArguments(T_Debug);

        rv.args.reserve(512, 64);

        rv.workGroupSize.x = 256;
        rv.workGroupSize.y = 1;
        rv.workGroupSize.z = 1;

        size_t wiX = 1;
        size_t wiY = 1;
        size_t wiZ = 1;
        for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
            wiX *= problem.freeSizeA(i);
        for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
            wiY *= problem.freeSizeB(i);
        for(size_t i = 0; i < problem.batchIndices().size(); i++)
            wiZ *= problem.batchSize(i);

        size_t vw = 1;
        if(wiX * wiY * wiZ > 2048)
        {
            //reach threashhold to trigger wider load
            if(problem.freeSizeA(0) % 4 == 0
               && DataTypeInfo::Get(problemType.aType).elementSize
                      < DataTypeInfo::Get(rocisa::DataType::Double).elementSize)
                vw = 4;
            else if(problem.freeSizeA(0) % 2 == 0
                    && DataTypeInfo::Get(problemType.aType).elementSize
                           < DataTypeInfo::Get(rocisa::DataType::ComplexDouble).elementSize)
                vw = 2;
        }

        uint32_t gsu
            = sizeMapping.globalAccumulation == 1
                  ? 1
                  : (problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal);

        if(sizeMapping.isStreamK())
        {
            // If using post kernel with stream-k then it is doing parallel reduciton
            // Calculate the splitting factor
            auto tiles = problem.getNumTiles(sizeMapping, 1);
            gsu = usesStreamKSpatialCluster()
                      ? sk.clusterSchedule.parallelSplits
                      : static_cast<uint32_t>(streamKParallelSplit(sk, tiles));
        }
        rv.kernelName = outputConversionKernelName(problem, inputs, vw, gsu);
        int additionalPaddingPerBatchGeneralBatch = 0;
        if(problem.batchMode() == ContractionProblemGemm::BATCHMODE::STRIDED)
            rv.numWorkGroups.x = CeilDivide(wiX * wiY * wiZ, rv.workGroupSize.x * vw);
        else
        {
            rv.numWorkGroups.x = CeilDivide(wiX * wiY, rv.workGroupSize.x * vw) * wiZ;
            int extra_work_items = (wiX * wiY) % (rv.workGroupSize.x * vw);
            additionalPaddingPerBatchGeneralBatch = extra_work_items > 0 ? (rv.workGroupSize.x * vw) - extra_work_items : 0;
        }
        rv.numWorkGroups.y = 1;
        rv.numWorkGroups.z = 1;

        rv.numWorkItems.x = rv.workGroupSize.x * rv.numWorkGroups.x;
        rv.numWorkItems.y = rv.workGroupSize.y * rv.numWorkGroups.y;
        rv.numWorkItems.z = rv.workGroupSize.z * rv.numWorkGroups.z;

        outputConversionCallArgs<T_Debug>(problem, inputs, 0, rv.args, sk, autoGsuVal,
                                          resolvedGlobalAccumulation,
                                          additionalPaddingPerBatchGeneralBatch);

        //@TODO determine if this is needed, may not end up in the same code object file
        rv.codeObjectFile = codeObjectFilename.load();
        rv.isHelperKernel = true;

        if(problemType.stochasticRounding)
        {
            // generate seed from random generator
            std::random_device                      rd;
            std::mt19937                            gen(rd());
            std::uniform_int_distribution<uint32_t> distribution(0, 0xFFFFFFFF);
            uint32_t                                seed = distribution(gen);
            rv.args.append<uint32_t>("RNDSeed", seed);
        }
        return rv;
    }

    template <typename KA>
    void ContractionSolution::calculateConversionCallWorkGroupItems(
        std::vector<ContractionSolution::Problem> const& problems,
        size_t&                                          vw,
        const TensileLite::dim3&                         workGroupSize,
        TensileLite::dim3&                               numWorkGroups,
        TensileLite::dim3&                               numWorkItems,
        KA&                                              h_args) const
    {
        if constexpr(std::is_same<KA, KernelArguments>::value)
        {
            size_t wi_count = 0;
            for(int idx = 0; idx < problems.size(); idx++)
            {
                auto problem = problems[idx];

                size_t wiX = 1;
                size_t wiY = 1;
                size_t wiZ = 1;
                for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
                    wiX *= problem.freeSizeA(i);
                for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
                    wiY *= problem.freeSizeB(i);
                for(size_t i = 0; i < problem.batchIndices().size(); i++)
                    wiZ *= problem.batchSize(i);

                wi_count += (wiX * wiY * wiZ);
            }

            //reach threashhold to trigger wider load
            if(wi_count > 2048)
            {
                bool not4 = false;
                bool not2 = false;
                for(int idx = 0; idx < problems.size(); idx++)
                {
                    auto problem = problems[idx];
                    if(problem.freeSizeA(0) % 4 != 0
                       && DataTypeInfo::Get(problemType.aType).elementSize
                              < DataTypeInfo::Get(rocisa::DataType::Double).elementSize)
                        not4 = true;
                    if(problem.freeSizeA(0) % 2 != 0)
                        not2 = true;
                }

                if(!not4)
                    vw = 4;
                else if(!not2)
                    vw = 2;
            }
        }

        int32_t  wiLeft  = 0;
        uint32_t wiRight = 0;
        for(int idx = 0; idx < problems.size(); idx++)
        {
            if constexpr(!std::is_same<KA, KernelArgumentsCounter>::value)
            {
                auto problem = problems[idx];

                size_t wiX = 1;
                size_t wiY = 1;
                size_t wiZ = 1;
                for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
                    wiX *= problem.freeSizeA(i);
                for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
                    wiY *= problem.freeSizeB(i);
                for(size_t i = 0; i < problem.batchIndices().size(); i++)
                    wiZ *= problem.batchSize(i);

                numWorkGroups.x = CeilDivide(wiX * wiY * wiZ, workGroupSize.x * vw);

                numWorkItems.x += workGroupSize.x * numWorkGroups.x;

                if constexpr(std::is_same<KA, KernelArguments>::value)
                {
                    wiRight = numWorkItems.x;
                    h_args.template append<uint32_t>("wiTable", wiLeft);
                    wiLeft = wiRight;
                }
            }
            else
            {
                h_args.template append<uint32_t>("wiTable", wiLeft);
            }
        }

        if constexpr(!std::is_same<KA, KernelArgumentsCounter>::value)
        {
            numWorkGroups.y = 1;
            numWorkGroups.z = 1;
            numWorkItems.y  = workGroupSize.y * numWorkGroups.y;
            numWorkItems.z  = workGroupSize.z * numWorkGroups.z;
        }
    }

    template <bool T_Debug, typename KA>
    KernelInvocation ContractionSolution::generateOutputConversionCallGroupedGemm(
        std::vector<ContractionSolution::Problem> const& problems,
        ContractionSolution::GroupedInputs const&        inputs,
        Hardware const&                                  hardware,
        KA&                                              h_args) const
    {
        KernelInvocation rv;
        uint32_t         previousArgsSpaceOffsetInByte = 0;

        size_t vw = 1;
        if constexpr(std::is_same<KA, KernelArguments>::value)
        {
            previousArgsSpaceOffsetInByte = h_args.size();

            rv.args = KernelArguments(T_Debug);

            rv.args.reserve(512, 64);

            rv.workGroupSize.x = 256;
            rv.workGroupSize.y = 1;
            rv.workGroupSize.z = 1;

            rv.numWorkItems.x = 0;
        }

        calculateConversionCallWorkGroupItems(
            problems, vw, rv.workGroupSize, rv.numWorkGroups, rv.numWorkItems, h_args);

        uint32_t autoGsuVal = calculateAutoGSU(problems[0], &hardware);
        uint32_t gsu        = sizeMapping.globalAccumulation == 1
                                  ? 1
                                  : (problems[0].getParams().gsu() > 0 ? problems[0].getParams().gsu()
                                                                       : autoGsuVal);

        if constexpr(std::is_same<KA, KernelArguments>::value)
        {
            rv.kernelName = outputConversionKernelName(problems[0], inputs.grouped[0], vw, gsu);
        }

        uint32_t workspaceOffsetInByte
            = this->requiredHostWorkspaceSizePerProblem * problems.size();
        for(int idx = 0; idx < problems.size(); idx++)
        {
            auto            problem = problems[idx];
            StreamKSettings sk;
            // Grouped GEMM does not resolve accumulation per launch.
            outputConversionCallArgs<T_Debug>(problem,
                                              inputs.grouped[idx],
                                              workspaceOffsetInByte,
                                              h_args,
                                              sk,
                                              autoGsuVal,
                                              sizeMapping.globalAccumulation);
            if constexpr(std::is_same<KA, KernelArguments>::value)
                workspaceOffsetInByte += requiredWorkspaceSize(problem, hardware);
        }

        if constexpr(std::is_same<KA, KernelArguments>::value)
        {
            uint8_t* d_args = (uint8_t*)(inputs.ws) + previousArgsSpaceOffsetInByte;
            rv.args.append<uint8_t*>("wiTablePtr", d_args);
            // For user input
            rv.args.append<void const*>("DeviceUserArguments", nullptr);
            rv.args.append<uint8_t*>("argsPtr", d_args + problems.size() * sizeof(uint32_t));
            rv.args.append<uint32_t>("gemm_count", problems.size());
            rv.codeObjectFile = codeObjectFilename.load();
            rv.isHelperKernel = true;
        }

        return rv;
    }

    template <bool T_Debug>
    KernelInvocation ContractionSolution::updateUserArgsOutputConversionCallGroupedGemm(
        std::vector<ContractionSolution::Problem> const& problems,
        const void*                                      userArgs,
        const void*                                      workspace) const
    {
        KernelInvocation rv;
        uint32_t         previousArgsSpaceOffsetInByte = 0;
        // FIXME: Need to find a way to offset the arg spaces

        rv.args = KernelArguments(T_Debug);

        rv.args.reserve(512, 64);

        size_t vw = 1;

        rv.workGroupSize.x = 256;
        rv.workGroupSize.y = 1;
        rv.workGroupSize.z = 1;

        rv.numWorkItems.x = 0;

        int h_args = 0; // Dummy value
        calculateConversionCallWorkGroupItems(
            problems, vw, rv.workGroupSize, rv.numWorkGroups, rv.numWorkItems, h_args);

        // FIXME: No problem and input for kernel name
        // rv.kernelName = outputConversionKernelName(
        //     problems[0], inputs.grouped[0], vw, sizeMapping.globalSplitU);

        uint8_t* d_args = (uint8_t*)workspace + previousArgsSpaceOffsetInByte;
        rv.args.append<uint8_t*>("wiTablePtr", d_args);
        // For user input
        rv.args.append<void const*>("DeviceUserArguments", nullptr);
        rv.args.append<uint8_t*>("argsPtr", d_args + problems.size() * sizeof(uint32_t));
        rv.args.append<uint32_t>("gemm_count", problems.size());
        rv.codeObjectFile = codeObjectFilename.load();
        rv.isHelperKernel = true;

        return rv;
    }

    std::string ContractionSolution::outputConversionKernelName(Problem const&           problem,
                                                                ContractionInputs const& inputs,
                                                                size_t                   vw,
                                                                size_t                   gsu) const
    {
        auto inputTypeStr = (problem.a().dataType() == rocisa::DataType::Int8
                             || problem.a().dataType() == rocisa::DataType::Int32)
                                ? DataTypeInfo::Get(rocisa::DataType::Int32).abbrev
                            : problem.a().dataType() == rocisa::DataType::Double
                                ? DataTypeInfo::Get(rocisa::DataType::Double).abbrev
                                : DataTypeInfo::Get(rocisa::DataType::Float).abbrev;

        std::string name = concatenate("C",
                                       problem.cNames(),
                                       "_",
                                       inputTypeStr,
                                       DataTypeInfo::Get(problem.d().dataType()).abbrev);

        if(problemType.groupedGemm)
        {
            name += "_GG";
        }
        else if(!problemType.stridedBatched)
        {
            name += "_GB";
        }

        if(problemType.useBias)
        {
            auto s = rocisa::TypeAbbrev(problem.bias().dataType());
            if(problemType.useGradient)
            {
                if(problem.biasSrc() == ContractionProblemGemm::TENSOR::D)
                    s = rocisa::TypeAbbrev(problem.computeType());
                if(inputs.bias != nullptr)
                {
                    const char* alpha[5] = {"A", "B", "C", "D", "E"};
                    std::string ss;
                    for(auto it : problemType.biasSrcWhiteList)
                    {
                        if(it < 5)
                        {
                            ss += alpha[it];
                        }
                    }
                    name += ("_DBias" + s + "_BiasSrc" + ss);
                }
            }
            else
            {
                name += ("_Bias" + s);
            }
        }

        int factorDim
            = std::max(problemType.useGradient ? 0 : problemType.useBias,
                       scaleAlphaVectorMode(problemType.useScaleAlphaVec));
        if(factorDim)
        {
            if(factorDim == 2)
                name += ("_FDN");
            else if(factorDim == 3)
                name += ("_FDMN");
        }

        if(problemType.useE)
        {
            auto s = rocisa::TypeAbbrev(
                problem.tensors()[ContractionProblemGemm::TENSOR::E].dataType());
            if(problemType.useGradient)
            {
                name += ("_Grad" + s);
            }
            else
            {
                name += ("_Aux" + s);
            }
        }

        if(problemType.useGateResidual)
        {
            auto gateDtype = problem.useGateResidual()
                                 ? problem.tensor(ContractionProblemGemm::TENSOR::GATE_RESIDUAL).dataType()
                                 : problemType.gateResidualDataTypeWhiteList.at(0);
            name += ("_Gate" + rocisa::TypeAbbrev(gateDtype));
        }

        if(problemType.activationType != ActivationType::None)
        {
            if(problemType.activationType == ActivationType::All)
            {
                name += "_A";
            }
            else if(problemType.activationType == ActivationType::Hipblaslt_all)
            {
                name += "_HA";
            }
            else
            {
                std::string actName = ToString(problemType.activationType);
                std::transform(actName.begin(), actName.end(), actName.begin(), ::toupper);
                name += actName;
            }

            name += rocisa::TypeAbbrev(problemType.activationComputeDataType);

            if(problemType.activationNoGuard)
            {
                name += "ng";
            }
        }

        if(problemType.useScaleAB == "Scalar")
        {
            name += ("_ScaleAB");
        }
        else if(problemType.useScaleAB == "Vector")
        {
            name += ("_ScaleABVec");
        }
        if(problemType.useScaleCD)
        {
            name += ("_ScaleCD");
        }

        if(problemType.useScaleAlphaVec)
        {
            name += ("_ScaleAlphaVec");
        }

        if(scaleAlphaSupportsDeviceScalar(problemType.useScaleAlphaVec))
        {
            name += "_DSA";
        }

        uint32_t gsuTemp = gsu - 1;
        gsuTemp |= gsuTemp >> 1;
        gsuTemp |= gsuTemp >> 2;
        gsuTemp |= gsuTemp >> 4;
        gsuTemp |= gsuTemp >> 8;
        gsuTemp |= gsuTemp >> 16;
        gsuTemp++;

        name += "_PostGSU"
                + std::to_string(
                    std::min(static_cast<decltype(sizeMapping.globalSplitUPGR)>(gsuTemp),
                             sizeMapping.globalSplitUPGR));

        name += "_VW" + std::to_string(vw);
        if(problemType.useGateResidual)
        {
            name += "_GateR";
        }
        return name;
    }

    template <bool T_Debug>
    KernelInvocation
        ContractionSolution::generateReductionCall(Problem const&           problem,
                                                   ContractionInputs const& inputs) const
    {
        TensorDescriptor const& c = problem.c();
        TensorDescriptor const& d = problem.d();
        TensorDescriptor const& e = problem.tensor(ContractionProblemGemm::TENSOR::E);

        KernelInvocation rv;

        rv.args = KernelArguments(T_Debug);

        rv.args.reserve(512, 64);

        size_t threads = 256;
        size_t mt0     = 256;
        size_t mt1     = 1;
        size_t vw      = 1;
        // TODO: Currently only support bias reduction
        if(problem.d().sizes()[1] >= 8192)
        {
            threads = 1024;
            mt1     = 32;
            vw      = 4;
        }
        else if(problem.d().sizes()[1] >= 32)
        {
            mt1 = 32;
        }
        else
        {
            // MT1 should be the power of 2 to match setting in tensileLite
            mt1 = static_cast<int>(pow(2, ceil(log2(mt1))));
            if(mt1 == 0)
                mt1 = 1;
        }
        mt0 = threads / mt1;

        rv.kernelName = outputReductionKernelName(problem, inputs, mt0, mt1, vw);

        rv.workGroupSize.x = threads;
        rv.workGroupSize.y = 1;
        rv.workGroupSize.z = 1;

        // TODO: Currently only support bias reduction
        rv.numWorkGroups.x = CeilDivide(problem.d().sizes()[0], (mt0 * vw));
        rv.numWorkGroups.y = 1;
        rv.numWorkGroups.z = 1;

        rv.numWorkItems.x = rv.workGroupSize.x * rv.numWorkGroups.x;
        rv.numWorkItems.y = rv.workGroupSize.y * rv.numWorkGroups.y;
        rv.numWorkItems.z = rv.workGroupSize.z * rv.numWorkGroups.z;

        // FIXME: Need to check the formula for batch > 1
        rv.args.append<void*>("WS", inputs.ws);
        rv.args.append<void const*>("bias", inputs.bias);
        for(size_t i = 0; i < 2; i++)
        {
            rv.args.append<uint32_t>(concatenate_if<T_Debug>("size_", i), problem.d().sizes()[i]);
        }
        rv.args.append<uint32_t>("strideDJ", d.sizes()[0]);

        //@TODO determine if this is needed, may not end up in the same code object file
        rv.codeObjectFile = codeObjectFilename.load();
        rv.isHelperKernel = true;

        return rv;
    }

    KernelInvocation ContractionSolution::generateCommWaitCall(Problem const&           problem,
                                                               ContractionInputs const& inputs) const
    {
        if(problemType.fusedA2A != FusedA2A::GemmA2A || problem.fusedA2A() != FusedA2A::GemmA2A)
            throw std::runtime_error("[fused-a2a] CommWait requires a GemmA2A solution and problem");

        const uint32_t world = problem.world();
        if(!fusedA2AWorldSizeValid(static_cast<int>(world)) || inputs.fusedA2AMyRank >= world)
            throw std::runtime_error("[fused-a2a] CommWait: invalid world "
                                     + std::to_string(world) + " or rank "
                                     + std::to_string(inputs.fusedA2AMyRank));

        void* flagBlock = inputs.fusedA2APeers[inputs.fusedA2AMyRank][FUSED_A2A_SLOT_FLAG_PTR];
        if(flagBlock == nullptr)
            throw std::runtime_error("[fused-a2a] CommWait: null local flag pointer");

        const uint32_t amTiles = fusedA2AAmTiles(static_cast<uint32_t>(problem.fusedA2AExtent()),
                                                 sizeMapping.macroTile.x);
        const uint32_t skip    = (amTiles == 0 || problem.freeSizeB(0) == 0) ? 1u : 0u;

        KernelInvocation rv;
        rv.args = KernelArguments(false);
        rv.args.reserve(32, 4);

        rv.kernelName    = FUSED_A2A_COMM_WAIT_KERNEL;
        rv.workGroupSize = dim3(FUSED_A2A_COMM_WAIT_THREADS, 1, 1);
        rv.numWorkGroups = dim3(1, 1, 1);
        rv.numWorkItems  = dim3(FUSED_A2A_COMM_WAIT_THREADS, 1, 1);

        rv.args.append<void*>("flagBlock", flagBlock);
        rv.args.append<uint32_t>("world", world);
        rv.args.append<uint32_t>("skip", skip);

        rv.codeObjectFile = codeObjectFilename.load();
        rv.isHelperKernel = true;

        return rv;
    }

    std::string ContractionSolution::outputReductionKernelName(Problem const&           problem,
                                                               ContractionInputs const& inputs,
                                                               size_t                   mt0,
                                                               size_t                   mt1,
                                                               size_t                   vw) const
    {
        auto&       biasTensor = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
        std::string name       = concatenate("D",
                                       problem.dNames(),
                                       "_",
                                       DataTypeInfo::Get(biasTensor.dataType()).abbrev,
                                       DataTypeInfo::Get(problem.betaType()).abbrev);
        name += concatenate("_MT", mt0, "x", mt1);
        name += concatenate("_VW", vw);
        name += "_Reduction";

        return name;
    }

    std::vector<KernelInvocation> ContractionSolution::solve(ContractionProblem const& problem,
                                                             ProblemInputs const&      inputs,
                                                             Hardware const&           hardware,
                                                             void*       hipHostMemory,
                                                             size_t      hipHostMemorySize,
                                                             hipStream_t stream) const
    {
        if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(&problem))
        {
            auto gemmInputs = dynamic_cast<ContractionInputs const*>(&inputs);
            return solve((*gemmProblem), (*gemmInputs), hardware);
        }
        else if(auto groupedProblem = dynamic_cast<ContractionProblemGroupedGemm const*>(&problem))
        {
            auto& gemms         = groupedProblem->gemms;
            auto  groupedInputs = dynamic_cast<ContractionGroupedInputs const*>(&inputs);
            return solveGroupedGemm(
                gemms, (*groupedInputs), hardware, hipHostMemory, hipHostMemorySize, stream);
        }
        else
        {
            throw std::runtime_error("Failed to cast problem type.");
        }
    }

    // For Tensile debugging, will allocate and initialize DeviceUserArguments with the problems and inputs.
    std::vector<KernelInvocation>
        ContractionSolution::solveTensileGPU(ContractionProblem const& problem,
                                             ProblemInputs const&      inputs,
                                             Hardware const&           hardware,
                                             void**                    dUA,
                                             void**                    dUAHost,
                                             void*                     hipHostMemory,
                                             size_t                    hipHostMemorySize,
                                             hipStream_t               stream) const
    {
        // Since we now use universal args, we block globalSplitU here if using UserArgs
        if((sizeMapping.globalSplitU > 1 || sizeMapping.globalSplitU == -1)
           && sizeMapping.globalAccumulation != 3)
        {
            KernelInvocation dummyrv;
            dummyrv.kernelName = "";

            dummyrv.args = KernelArguments(false);

            dummyrv.workGroupSize.x = 1;
            dummyrv.workGroupSize.y = 1;
            dummyrv.workGroupSize.z = 1;

            dummyrv.numWorkItems.x = 1;
            dummyrv.numWorkItems.y = 1;
            dummyrv.numWorkItems.z = 1;

            dummyrv.sharedMemBytes = 0;
            return {dummyrv};
        }
        if(auto groupedProblem = dynamic_cast<ContractionProblemGroupedGemm const*>(&problem))
        {
            auto& gemms         = groupedProblem->gemms;
            auto  groupedInputs = dynamic_cast<ContractionGroupedInputs const*>(&inputs);
            return solveTensileGroupedGemmGPU(gemms,
                                              (*groupedInputs),
                                              hardware,
                                              dUA,
                                              dUAHost,
                                              hipHostMemory,
                                              hipHostMemorySize,
                                              stream);
        }
        else
        {
            throw std::runtime_error("Failed to cast problem type.");
        }
    }

    namespace
    {
        size_t getPersistentGridImpl(ContractionSolution const& self,
                             ContractionProblemGemm const& problem,
                             Hardware const&               hardware,
                             size_t                        tiles,
                             origami::reduction_t          reductionStrat,
                             bool const*                   sk5EffectiveDynamic,
                             bool*                         outFixedGridUsed      = nullptr,
                             bool*                         outTreeBoundsFallback = nullptr,
                             bool*                         outClusterDPGridClamp = nullptr,
                             size_t*                       outSelectedGrid       = nullptr,
                             StreamK::Dynamic::KernelArguments const* dynamicSplit = nullptr);
    }

    void ContractionSolution::validatePersistentLoopArgsVersion() const
    {
        sizeMapping.validateExecutionPolicy();
        const int version = internalArgsSupport.persistentLoopArgsVersion;
        const int outerVersion = internalArgsSupport.version;
        if(outerVersion < 0 || outerVersion > 3)
            throw std::runtime_error("Unsupported kernel argument protocol version");
        if(version < 0 || version > 3 || (version == 1 && !sizeMapping.isPersistentDataParallel())
           || (version == 2 && !sizeMapping.isStreamK()))
            throw std::runtime_error("Invalid persistent loop argument layout for execution policy");
        if(version == 1 && outerVersion != 3)
            throw std::runtime_error("DataParallel argument layout version 1 requires KernArgsVersion=3");
        if(version == 2 && outerVersion != 3)
            throw std::runtime_error("StreamK cluster argument layout version 2 requires KernArgsVersion=3");
        // Layout 3 is layout 0 plus post kernels; older runtimes reject it at load.
        if(version == 3 && (outerVersion != 3 || customKernel.postKernels.empty()))
            throw std::runtime_error(
                "Argument layout version 3 requires KernArgsVersion=3 and post kernels");
        if(version == 3 && !sizeMapping.isStreamK())
            throw std::runtime_error("Argument layout version 3 requires a StreamK solution");
        if(version != 3 && !customKernel.postKernels.empty())
            throw std::runtime_error("Post kernels require argument layout version 3");
    }

    namespace
    {
        bool isRocRollerStreamKArg(CustomArgSemantic semantic)
        {
            switch(semantic)
            {
            case CustomArgSemantic::RR_SKNumTilesN:
            case CustomArgSemantic::RR_SKNumWGs:
            case CustomArgSemantic::RR_SKNumSKTiles:
            case CustomArgSemantic::RR_SKNumSKTilesPerWG:
            case CustomArgSemantic::RR_SKNumDPTiles:
            case CustomArgSemantic::RR_SKNumDPTilesPerWG:
            case CustomArgSemantic::RR_SKMagicMultipleIters:
            case CustomArgSemantic::RR_SKMagicShiftsIters:
            case CustomArgSemantic::RR_SKMagicMultipleNumTilesN:
            case CustomArgSemantic::RR_SKMagicShiftsNumTilesN:
                return true;
            default:
                return false;
            }
        }

        // Stream-K words of the DynamicWorkQueue and Hybrid layouts.
        bool isDynamicStreamKArg(CustomArgSemantic semantic)
        {
            switch(semantic)
            {
            case CustomArgSemantic::TotalItems:
            case CustomArgSemantic::SKTiles:
            case CustomArgSemantic::SKSplit:
            case CustomArgSemantic::SKItersPerWI:
            case CustomArgSemantic::HybridMagicNumberItersPerTileOrTotalItems:
            case CustomArgSemantic::HybridMagicShiftItersPerTileOrSKTiles:
            case CustomArgSemantic::HybridSKItersPerWGOrSKSplit:
            case CustomArgSemantic::HybridSKGridOrSKItersPerWI:
            case CustomArgSemantic::HybridSKTilesAndSplitOrSKGrid:
                return true;
            default:
                return false;
            }
        }
    }

    void ContractionSolution::validateCustomPostKernels() const
    {
        std::array<bool, static_cast<size_t>(CustomReductionMode::Count)> modes{};
        for(auto mode : customKernel.streamKReductions)
        {
            const auto i = static_cast<size_t>(mode);
            if(i >= modes.size() || modes[i])
                throw std::runtime_error(
                    "CustomKernel.streamKReductions must be distinct known modes");
            modes[i] = true;
        }
        if(customKernel.streamKReductions.empty())
            throw std::runtime_error("Custom kernel must support at least one reduction mode");
        if(customKernel.grid.x == CustomGridSize::TilesBands
           || customKernel.grid.y == CustomGridSize::TilesBands
           || customKernel.grid.z == CustomGridSize::TilesBands)
            throw std::runtime_error("The main kernel grid must not use TilesBands");
        if(!customKernel.postKernels.empty() && problemType.groupedGemm)
            throw std::runtime_error("Post kernels do not support grouped GEMM");
        if(!customKernel.postKernels.empty() && !handwrittenCustomKernel())
            throw std::runtime_error("Post kernels require a handwritten custom kernel");
        if((modes[static_cast<size_t>(CustomReductionMode::Parallel)]
            || !customKernel.postKernels.empty())
           && !sizeMapping.isStreamK())
            throw std::runtime_error(
                "Parallel reduction and post kernels require a StreamK solution");

        std::array<bool, static_cast<size_t>(CustomPostKernelKind::Count)> kinds{};
        for(auto const& post : customKernel.postKernels)
        {
            const auto i = static_cast<size_t>(post.kind);
            if(i >= kinds.size() || kinds[i])
                throw std::runtime_error("Post kernels must have distinct known kinds");
            kinds[i]            = true;
            const auto expected = concatenate(customKernel.name, "_", post.kind);
            if(post.name != expected)
                throw std::runtime_error(concatenate("Post kernel must be named ", expected));
            if(post.version != 1)
                throw std::runtime_error(
                    concatenate("Post kernel ", post.name, " has unsupported version"));
            if(post.threads.x == 0 || post.threads.y == 0 || post.threads.z == 0 || post.bands == 0)
                throw std::runtime_error(
                    concatenate("Post kernel ", post.name, " needs threads and bands"));
        }
        if(modes[static_cast<size_t>(CustomReductionMode::Parallel)]
           != kinds[static_cast<size_t>(CustomPostKernelKind::StreamKReduce)])
            throw std::runtime_error(
                "Parallel reduction requires a streamKReduce post kernel and vice versa");
        // SKSplitFactor tells the modes apart and gives the reducer the split
        // count; the partials live in the workspace.
        auto hasSplitArgs = [](std::vector<CustomArgDefinition> const& args) {
            auto has = [&](CustomArgSemantic semantic) {
                return std::any_of(args.begin(), args.end(), [&](auto const& arg) {
                    return arg.semantic == semantic;
                });
            };
            return has(CustomArgSemantic::SKSplitFactor)
                   && has(CustomArgSemantic::AddressWorkspace);
        };
        if(modes[static_cast<size_t>(CustomReductionMode::Parallel)])
        {
            if(!hasSplitArgs(customKernel.args))
                throw std::runtime_error("Parallel reduction requires main kernel args "
                                         "SKSplitFactor and AddressWorkspace");
            for(auto const& post : customKernel.postKernels)
                if(post.kind == CustomPostKernelKind::StreamKReduce && !hasSplitArgs(post.args))
                    throw std::runtime_error("Parallel reduction requires streamKReduce args "
                                             "SKSplitFactor and AddressWorkspace");
        }
        // The partials start at the workspace base, where amax and bias-gradient
        // scratch would also go.
        if(!customKernel.postKernels.empty()
           && (problemType.outputAmaxD || (problemType.useGradient && problemType.useBias)))
            throw std::runtime_error(
                "Post kernels do not support amax output or bias-gradient reductions");
        // The tile count already includes the batch. A dynamic work queue, which
        // Hybrid may also pick, never runs a handwritten kernel's parallel
        // reduction and needs the flags the data-parallel clamp drops.
        if(!customKernel.postKernels.empty()
           && (customKernel.grid.x != CustomGridSize::StreamKNoBatch
               || customKernel.grid.y != CustomGridSize::One
               || customKernel.grid.z != CustomGridSize::One))
            throw std::runtime_error(
                "Post kernels require the main kernel grid [StreamKNoBatch, One, One]");
        if(!customKernel.postKernels.empty()
           && (sizeMapping.hasDynamicAssignment() || sizeMapping.hasHybridAssignment()))
            throw std::runtime_error("Post kernels require StaticGrid work assignment");
        for(auto const& post : customKernel.postKernels)
        {
            // The host resolves the rocRoller grid from the main kernel only.
            bool rocRoller = post.grid.x == CustomGridSize::RocRollerStreamKGrid
                             || post.grid.y == CustomGridSize::RocRollerStreamKGrid
                             || post.grid.z == CustomGridSize::RocRollerStreamKGrid;
            for(auto const& arg : post.args)
            {
                if(isDynamicStreamKArg(arg.semantic))
                    throw std::runtime_error(concatenate("Post kernel argument ",
                                                         toString(arg.semantic),
                                                         " is not a StaticGrid argument"));
                rocRoller = rocRoller || isRocRollerStreamKArg(arg.semantic);
            }
            if(rocRoller)
                throw std::runtime_error(
                    "Post kernels must not use rocRoller Stream-K arguments or grid");
        }
        if(modes[static_cast<size_t>(CustomReductionMode::Parallel)]
           && ((customKernel.workspaceType != CustomWorkspaceType::StreamK
                && customKernel.workspaceType != CustomWorkspaceType::StreamKWithReduction)
               || customKernel.workspaceSizePerElemC == 0))
            throw std::runtime_error(
                "Parallel reduction requires a Stream-K workspace with workspaceSizePerElemC");
    }

    void ContractionSolution::validateStreamKClusterDescriptor() const
    {
        if(handwrittenCustomKernel())
            throw std::runtime_error("External custom kernels do not support StreamK scheduling ABI 2");
    }

    void ContractionSolution::validatePersistentLoopArgs() const
    {
        validatePersistentLoopArgsVersion();
        const int version = internalArgsSupport.persistentLoopArgsVersion;
        if(usesStreamKSpatialCluster())
        {
            const auto& c = sizeMapping.clusterDim;
            const bool supportedShape = c.z == 1 && c.x > 0 && c.x < 16
                && c.y > 0 && c.y <= 8 && (c.x & (c.x - 1)) == 0
                && (c.y & (c.y - 1)) == 0 && c.x * c.y >= 2 && c.x * c.y <= 16;
            if(!sizeMapping.isStreamK() || !sizeMapping.hasStaticAssignment()
               || sizeMapping.streamKAtomic || sizeMapping.prefetchAcrossPersistent
               || !supportedShape)
                throw std::runtime_error("StreamK cluster multicast requires static non-atomic scheduling, a supported spatial cluster, and PAP off");
            if(problemType.outputAmaxD)
                throw std::runtime_error("StreamK cluster multicast does not support amax reductions");
            if(problemType.useGradient && problemType.useBias)
                throw std::runtime_error("StreamK cluster multicast does not support bias-gradient reductions");
            validateStreamKClusterDescriptor();
            return;
        }
        validateCustomPostKernels();
        if(customKernel.name.empty())
            return;
        // These layouts launch launch.grid without rounding it to the cluster.
        if(handwrittenCustomKernel() && sizeMapping.isStreamK()
           && (sizeMapping.clusterDim.x > 1 || sizeMapping.clusterDim.y > 1))
            throw std::runtime_error("Handwritten custom Stream-K kernels require ClusterDim [1, 1]");

        if(version == 0 || version == 3)
        {
            auto refusePersistentGrid = [](std::vector<CustomArgDefinition> const& args) {
                for(auto const& arg : args)
                    if(arg.semantic == CustomArgSemantic::PersistentGrid)
                        throw std::runtime_error(
                            "PersistentGrid requires persistent loop argument layout 1");
            };
            refusePersistentGrid(customKernel.args);
            for(auto const& post : customKernel.postKernels)
                refusePersistentGrid(post.args);
            return;
        }

        const std::array<CustomArgSemantic, 2> dataParallelArgSemantics{
            CustomArgSemantic::ItersPerTile, CustomArgSemantic::PersistentGrid};
        size_t count = 0, previous = 0;
        for(size_t i = 0; i < customKernel.args.size(); ++i)
        {
            const auto& arg = customKernel.args[i];
            switch(arg.semantic)
            {
            case CustomArgSemantic::MagicNumberItersPerTile:
            case CustomArgSemantic::MagicShiftItersPerTile:
            case CustomArgSemantic::TotalIters:
            case CustomArgSemantic::SKItersPerWG:
            case CustomArgSemantic::SKGrid:
            case CustomArgSemantic::SKTilesAndSplit:
            case CustomArgSemantic::TotalItems:
            case CustomArgSemantic::SKTiles:
            case CustomArgSemantic::SKSplit:
            case CustomArgSemantic::SKItersPerWI:
            case CustomArgSemantic::HybridMagicNumberItersPerTileOrTotalItems:
            case CustomArgSemantic::HybridMagicShiftItersPerTileOrSKTiles:
            case CustomArgSemantic::HybridSKItersPerWGOrSKSplit:
            case CustomArgSemantic::HybridSKGridOrSKItersPerWI:
            case CustomArgSemantic::HybridSKTilesAndSplitOrSKGrid:
            case CustomArgSemantic::AddressWorkspace:
            case CustomArgSemantic::AddressFlags:
            case CustomArgSemantic::AddressSynchronizer:
            case CustomArgSemantic::Synchronizer:
            case CustomArgSemantic::GSUSync:
                throw std::runtime_error("DataParallel version-1 descriptor contains legacy scheduling or workspace arguments");
            case CustomArgSemantic::ItersPerTile:
            case CustomArgSemantic::PersistentGrid:
                if(count >= dataParallelArgSemantics.size() || arg.semantic != dataParallelArgSemantics[count]
                   || arg.type != CustomArgType::uint32 || arg.padding != 0
                   || (count != 0 && i != previous + 1))
                    throw std::runtime_error("Invalid DataParallel version-1 scheduling arguments");
                previous = i;
                ++count;
                break;
            default:
                break;
            }
        }
        if(version == 1
           && (count != dataParallelArgSemantics.size() || customKernel.workspaceType != CustomWorkspaceType::None
               || customKernel.workspaceSizePerElemC != 0 || customKernel.workspaceSizePerElemBias != 0))
            throw std::runtime_error("DataParallel version-1 descriptor requires two scheduling arguments and no partial workspace");
    }

    PersistentLaunchSettings ContractionSolution::resolvePersistentSettings(
        Problem const& problem, Hardware const& hardware) const
    {
        validatePersistentLoopArgsVersion();
        if(sizeMapping.isStreamK())
            return resolveStreamKSettings(problem, hardware);
        PersistentLaunchSettings launch;
        launch.tileProcessingStrategy = sizeMapping.tileProcessingStrategy;
        launch.workAssignment = sizeMapping.workAssignment;
        launch.effectiveWorkAssignment = sizeMapping.workAssignment;
        launch.argsVersion = internalArgsSupport.persistentLoopArgsVersion;
        if(!sizeMapping.isPersistent())
            return launch;
        // Retain the legacy DP tile count used by prediction and diagnostics;
        // its spatial block cap below uses calculateGrid's output-index ordering.
        launch.totalTiles = problem.getNumTiles(sizeMapping, 1);
        if(sizeMapping.isPersistentDataParallel())
            launch.grid = getPersistentGridImpl(*this, problem, hardware, launch.totalTiles,
                                                origami::reduction_t::none, nullptr,
                                                nullptr, nullptr, &launch.clusterGridClamp,
                                                &launch.selectedGrid);
        return launch;
    }

    void ContractionSolution::printPersistentLaunchSummary(
        std::ostream& os, Problem const&, PersistentLaunchSettings const& launch) const
    {
        os << "TensileLite::PERSISTENT LAUNCH SUMMARY kernel='" << kernelName << "'\n"
           << "  TileProcessingStrategy=" << toString(launch.tileProcessingStrategy)
           << " WorkAssignment=" << toString(launch.workAssignment)
           << " EffectiveWorkAssignment=" << toString(launch.effectiveWorkAssignment) << "\n"
           << "  PersistentGrid=" << launch.grid << " SelectedGrid=" << launch.selectedGrid
           << " TotalTiles=" << launch.totalTiles << " WorkspaceBytes=" << launch.workspaceBytes
           << " ClusterGridClamp=" << (launch.clusterGridClamp ? "yes" : "no")
           << " PersistentLoopArgsVersion=" << launch.argsVersion << "\n";
    }

    std::vector<KernelInvocation>
        ContractionSolution::solve(ContractionSolution::Problem const& problem,
                                   ContractionSolution::Inputs const&  inputs,
                                   Hardware const&                     hardware) const
    {
        if(problemType.fusedA2A != problem.fusedA2A())
            throw std::runtime_error("[fused-a2a] solution is " + ToString(problemType.fusedA2A)
                                     + ", problem is " + ToString(problem.fusedA2A()));
        calculateAutoGSU(problem, &hardware);
        if(Debug::Instance().printWinningKernelName())
            std::cout << "Running kernel: " << this->KernelName()
                      << " [MatchingTag: " << this->matchingTag() << "]" << std::endl;

        // retreive alpha/beta type set via setAlpha/BetaType()
        auto alphaType = problem.alphaType();
        auto betaType  = problem.betaType();

        // TODO: Some gtests are passing the "problem" without actually defining the
        // alpha/beta type (alphaType and betaType remain None).
        // Until we fix those gtests, we need to keep this condition to adjust the missing
        // alpha/beta data types.
        if(alphaType == rocisa::DataType::None)
        {
            alphaType = problemType.aType == rocisa::DataType::BFloat16 ? rocisa::DataType::Float
                                                                        : problemType.dType;
        }
        if(betaType == rocisa::DataType::None)
        {
            betaType = alphaType;
        }

        bool debug = Debug::Instance().printKernelArguments() || this->kernelArgsLog;

        int boundSize = 1;
        for(size_t i = 0; i < problem.boundIndices().size(); i++)
            boundSize *= problem.boundSize(i);

        // A device scalar replaces the inline alpha, but its value cannot be read safely on the
        // host. Conservatively require A/B whenever K is non-zero in device-scalar mode.
        bool const alphaMayBeNonzero
            = problem.getParams().deviceScalarAlpha() || !CompareValue(inputs.alpha, (double)0);
        if((alphaMayBeNonzero && (boundSize != 0))
           && ((problem.stridedBatched() && (inputs.a == nullptr || inputs.b == nullptr))
               || (!problem.stridedBatched()
                   && (inputs.batchA == nullptr || inputs.batchB == nullptr))))
        {
            std::string matrixID = inputs.a == nullptr ? "A" : "B";
            std::string msg      = std::string("Unsupported nullptr for ") + matrixID
                              + std::string(" when (Alpha !=0) && (K != 0)\n");
            throw std::runtime_error(msg.c_str());
        }

        // Check if alpha matches problem definition
        if(!problem.getParams().deviceScalarAlpha()
           && problem.alphaRestriction() != ScalarValue::Any
           && problem.alphaRestriction() != toScalarValueEnum(inputs.alpha))
        {
            std::stringstream inputValue;
            inputValue << ToString(inputs.alpha);
            std::string msg = std::string("Alpha value ") + inputValue.str()
                              + std::string(" doesn't match that set in problem: ")
                              + ToString(problem.alphaRestriction());
            throw std::runtime_error(msg.c_str());
        }

        // Check if beta matches problem definition
        if(problem.betaRestriction() != ScalarValue::Any
           && problem.betaRestriction() != toScalarValueEnum(inputs.beta))
        {
            std::stringstream inputValue;
            inputValue << ToString(inputs.beta);
            std::string msg = std::string("Beta value ") + inputValue.str()
                              + std::string(" doesn't match that set in problem: ")
                              + ToString(problem.betaRestriction());
            throw std::runtime_error(msg.c_str());
        }

        if(problem.cEqualsD() && inputs.c != inputs.d)
            throw std::runtime_error(
                "ContractionProblemGemm has cEqualsD set, but pointers for c and d are not equal");

        std::vector<KernelInvocation> rv;

        auto autoGsuVal = calculateAutoGSU(problem, &hardware);
        auto gsu        = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal;
        if(gsu > 1 && sizeMapping.globalAccumulation != 2 && sizeMapping.globalAccumulation != 3)
        {
            if(debug)
                rv.push_back(generateBetaOnlyCall<true>(problem, inputs));
            else
                rv.push_back(generateBetaOnlyCall<false>(problem, inputs));
        }

        PersistentLaunchSettings launch;
        bool customStreamK = customKernel.workspaceType == CustomWorkspaceType::StreamK || customKernel.workspaceType == CustomWorkspaceType::StreamKWithReduction;
        sizeMapping.validateExecutionPolicy();
        if(sizeMapping.isPersistentDataParallel())
        {
            if(gsu > 1)
                throw std::runtime_error("DataParallel persistent execution does not support GlobalSplitU > 1");
            launch = resolvePersistentSettings(problem, hardware);
            if(Debug::Instance().printPersistentLaunchSummary())
                printPersistentLaunchSummary(std::cerr, problem, launch);
        }
        else if(sizeMapping.isStreamK() || customStreamK)
        {
            size_t tiles         =  0;
            if (customKernel.name.empty() || customKernel.generated)
                tiles = problem.getNumTiles(sizeMapping, 1);
            else
            {
                dim3 dimTiles;
                calculateTiles(dimTiles, problem);
                tiles = dimTiles.x * dimTiles.y * dimTiles.z;
            }
            // Deliberate deviation from the previous ordering, which called
            // computeStreamKDecisions() ahead of the guard and used
            // skDecisions.isDynamic as the predicate. Here the predicate is
            // derived inline from the cheap SK5 sub-mode query, so the XCD
            // support guard runs BEFORE any grid / reduction / workspace work:
            // the decisions call would redo getSKReduction() and getPersistentGridImpl()
            // on the hot dispatch path, and its helpers can write TENSILE_DB
            // diagnostics to stderr, so a solution the guard is about to reject
            // would already have printed. The predicate value is unchanged --
            // computeStreamKDecisions() feeds the same effectiveDynamic to the
            // same StreamK::Dynamic::usesQueue(). It is still called below, but only
            // when the diagnostic launch summary is enabled.
            const bool effectiveDynamic = (sizeMapping.hasHybridAssignment())
                                              ? streamK5EffectiveDynamic(problem, hardware)
                                              : false;
            const bool dynamicQueuePath = StreamK::Dynamic::usesQueue(sizeMapping, effectiveDynamic);

            // Defensive: dynamic-queue / work-stealing StreamK solutions are
            // excluded from selection on devices whose runtime XCD count is not
            // a power of two or does not equal the baked per-XCD queue count
            // (see streamKDynamicQueueSupported() wired into softwarePredicate).
            // The normal path therefore never reaches solve() for such a
            // solution; a different (SK3-static / non-StreamK) solution serves
            // the GEMM instead. If we DO get here it means the software
            // predicate was bypassed (e.g. an explicit select-by-index), so
            // reject EXPLICITLY rather than silently running the fixed-mask
            // kernel with a mismatched queue count (which would corrupt
            // results).
            if(dynamicQueuePath && StreamK::Dynamic::queueUnsupported(hardware))
            {
                StreamK::Dynamic::warnQueueUnsupportedOnce(hardware);
                // Fail EARLY -- before grid resolution / kernel-arg packing --
                // when NUM_XCD is unknown (baked queue count == 0, e.g. missing
                // analyticalHardware). The kernel puts one counter per XCD at
                // the base of the flag region and starts its ready flags after
                // them, so an unknown queue count leaves getSKGrid unable to
                // tell how many flags are actually left to index; reject with
                // an actionable message instead.
                if(StreamK::Dynamic::bakedQueueCount(hardware) == 0)
                    throw std::runtime_error(
                        "hipBLASLt Error: StreamK dynamic-queue (work-stealing) requires a known "
                        "NUM_XCD (analyticalHardware unavailable); refusing to bound the StreamK "
                        "grid against a flag region whose per-XCD counter prefix is unknown. "
                        "Select a non-work-stealing solution instead.");
                throw std::runtime_error(
                    "hipBLASLt Error: StreamK dynamic-queue (work-stealing) solution selected on a "
                    "device whose XCD count is not a power of two or does not equal the compiled "
                    "per-XCD queue count; this kernel is unsupported here. "
                    "Select a non-work-stealing solution instead.");
            }

            // resolveStreamKSettings() produces what solve() launches: it runs
            // the same reduction selection, the same getPersistentGridImpl() call and
            // the same workspace-insufficient DP fallback requiredWorkspaceSize()
            // reports on, and additionally applies StreamK::reconcileReduction().
            launch = resolveStreamKSettings(
                problem, hardware, sizeMapping.hasHybridAssignment() ? &effectiveDynamic : nullptr);

            // Defense in depth: resolveStreamKSettings() demotes every
            // (parallel, F < 2) triple to tree, so this cannot fire today. Keep
            // it so a future path that bypasses that demotion fails loudly
            // rather than launching an inexpressible reduction.
            //
            // Deliberate behavior change: tiles == 0 throws here instead of
            // dividing by zero (grouped-GEMM callers report 0 tiles).
            if(launch.reduction == origami::reduction_t::parallel)
            {
                const size_t reductionTiles
                    = usesStreamKSpatialCluster() ? launch.clusterSchedule.blocks : tiles;
                size_t splittingFactor = 0;
                if(reductionTiles > 0)
                    splittingFactor
                        = usesStreamKSpatialCluster()
                              ? launch.grid / reductionTiles
                              : streamKParallelSplit(launch, tiles);
                if(splittingFactor < 2)
                {
                    throw std::runtime_error("hipblasLT Error: Cannot use Parallel reduction "
                                             "with StreamK kernel with splitting factor < 2\n");
                }
            }

            // Diagnostics only, and built lazily for the two reasons given above
            // the guard: computeStreamKDecisions() repeats getSKReduction() /
            // getPersistentGridImpl(), and its stderr notes must not print for a launch
            // the guard already rejected. Grid and reduction are overwritten from
            // the values solve() launches with (post all fallbacks, post
            // reconciliation), so the summary cannot drift from the real launch.
            if(Debug::Instance().printPersistentLaunchSummary())
            {
                StreamK::Decisions skDecisions
                    = computeStreamKDecisions(problem, hardware);
                skDecisions.setGrid(launch.grid);
                skDecisions.reduction = launch.reduction;
                printStreamKLaunchSummary(std::cerr, problem, skDecisions);
            }
        }

        const GSUSettings gsuSettings{problem.getAccumulation(hardware, sizeMapping, gsu)};

        // Evaluated immediately before dispatch: this is the first point at which
        // every value the kernel will see is final. The StreamK block above can
        // still rewrite launch.grid and launch.reduction, and globalAccumulation is only
        // resolved on the line above.
        checkUniformSummationOrder(
            problem, hardware, launch, gsuSettings.globalAccumulation, gsu, inputs.Synchronizer);

        // Temporary gating: only genuine handwritten/external custom kernels use
        // the generic generateCustomCall path (they have no other path). All
        // Tensile-generated kernels — including newer features like subtile,
        // gfx950, and StreamK work-stealing whose argument shapes have not been
        // fully validated through generateCustomCall — go through the proven
        // generateSingleCall path restored from develop, so their launch
        // arguments stay byte-identical to develop.
        std::vector<KernelInvocation> postCalls;
        if(handwrittenCustomKernel())
        {
            if(debug)
                rv.push_back(
                    generateCustomCall<true>(problem, inputs, hardware, launch, gsuSettings, &postCalls));
            else
                rv.push_back(
                    generateCustomCall<false>(problem, inputs, hardware, launch, gsuSettings, &postCalls));
        }
        else
        {
            if(debug)
                rv.push_back(generateSingleCall<true>(problem, inputs, hardware, launch, gsuSettings));
            else
                rv.push_back(generateSingleCall<false>(problem, inputs, hardware, launch, gsuSettings));
        }

        // Post kernels replace the output conversion.
        rv.insert(rv.end(), postCalls.begin(), postCalls.end());
        if(customKernel.postKernels.empty()
           && ((gsu > 1 && gsuSettings.globalAccumulation && gsuSettings.globalAccumulation != 3)
               || launch.reduction == origami::reduction_t::parallel))
        {
            if(debug)
                rv.push_back(generateOutputConversionCall<true>(
                    problem, inputs, launch, autoGsuVal, gsuSettings.globalAccumulation));
            else
                rv.push_back(generateOutputConversionCall<false>(
                    problem, inputs, launch, autoGsuVal, gsuSettings.globalAccumulation));
        }

        // The reduction of A is done in ConversionKernel when GSU > 1 in MultipleBuffer mode
        if(problemType.useBias && problemType.useGradient
           && (problem.biasSrc() == ContractionProblemGemm::TENSOR::D))
        {
            if(problem.d().dimensions() != 3)
            {
                throw std::runtime_error("Currently only supports bias reduction (m x n x batch)");
            }
            // Skip if output is null
            if(inputs.bias != nullptr)
            {
                if(debug)
                    rv.push_back(generateReductionCall<true>(problem, inputs));
                else
                    rv.push_back(generateReductionCall<false>(problem, inputs));
            }
        }

        return rv;
    }

    std::vector<KernelInvocation> ContractionSolution::solveGroupedGemm(
        std::vector<ContractionSolution::Problem> const& problems,
        ContractionSolution::GroupedInputs const&        inputs,
        Hardware const&                                  hardware,
        void*                                            hipHostMemory,
        size_t                                           hipHostMemorySize,
        hipStream_t                                      stream) const
    {
        if(!customKernel.postKernels.empty())
            throw std::runtime_error("Post kernels are not supported for grouped GEMM");
        if(Debug::Instance().printWinningKernelName())
            std::cout << "Running kernel: " << this->KernelName()
                      << " [MatchingTag: " << this->matchingTag() << "]" << std::endl;

        // retreive alpha/beta type set via setAlpha/BetaType()
        auto alphaType = problems[0].alphaType();
        auto betaType  = problems[0].betaType();

        // TODO: Some gtests are passing the "problem" without actually defining the
        // alpha/beta type (alphaType and betaType remain None).
        // Until we fix those gtests, we need to keep this condition to adjust the missing
        // alpha/beta data types.
        if(alphaType == rocisa::DataType::None)
        {
            alphaType = problemType.aType == rocisa::DataType::BFloat16 ? rocisa::DataType::Float
                                                                        : problemType.dType;
        }
        if(betaType == rocisa::DataType::None)
        {
            betaType = alphaType;
        }

        bool debug = Debug::Instance().printKernelArguments() || this->kernelArgsLog;

        auto autoGsuVal = calculateAutoGSU(problems[0], &hardware);
        auto gsu = problems[0].getParams().gsu() > 0 ? problems[0].getParams().gsu() : autoGsuVal;

        // Check for nullptrs if alpha is non-zero.
        for(int idx = 0; idx < problems.size(); idx++)
        {
            int boundSize = 1;
            for(size_t i = 0; i < problems[idx].boundIndices().size(); i++)
                boundSize *= problems[idx].boundSize(i);

            const auto n = problems[idx].freeSizeB(0);

            if(n
               && ((problems[idx].getParams().deviceScalarAlpha()
                    || !CompareValue(inputs.grouped[idx].alpha, (double)0))
                   && (boundSize != 0))
               && ((problems[idx].stridedBatched()
                    && (inputs.grouped[idx].a == nullptr || inputs.grouped[idx].b == nullptr))))
            {
                std::string matrixID = inputs.grouped[idx].a == nullptr ? "A" : "B";
                std::string msg      = std::string("Unsupported nullptr for ") + matrixID
                                  + std::string(" when (Alpha !=0) && (K != 0)\n");
                throw std::runtime_error(msg.c_str());
            }

            // Check if alpha matches problem definition
            if(!problems[idx].getParams().deviceScalarAlpha()
               && problems[idx].alphaRestriction() != ScalarValue::Any
               && problems[idx].alphaRestriction() != toScalarValueEnum(inputs.grouped[idx].alpha))
            {
                std::stringstream inputValue;
                inputValue << ToString(inputs.grouped[idx].alpha);
                std::string msg = std::string("Alpha value ") + inputValue.str()
                                  + std::string(" doesn't match that set in problem: ")
                                  + ToString(problems[idx].alphaRestriction());
                throw std::runtime_error(msg.c_str());
            }

            // Check if beta matches problem definition
            if(problems[idx].betaRestriction() != ScalarValue::Any
               && problems[idx].betaRestriction() != toScalarValueEnum(inputs.grouped[idx].beta))
            {
                std::stringstream inputValue;
                inputValue << ToString(inputs.grouped[idx].beta);
                std::string msg = std::string("Beta value ") + inputValue.str()
                                  + std::string(" doesn't match that set in problem: ")
                                  + ToString(problems[idx].betaRestriction());
                throw std::runtime_error(msg.c_str());
            }

            if(problems[idx].cEqualsD() && inputs.grouped[idx].c != inputs.grouped[idx].d)
                throw std::runtime_error(
                    "ContractionProblem has cEqualsD set, but pointers for c and d are not equal");

            // The grouped path never resolves a StreamK grid, so the gate gets
            // a default-constructed StreamKSettings whose grid is 0 - the
            // rejection any StreamK solution reaching here fails on, and the
            // guard that keeps the split arithmetic below from dividing by it.
            checkUniformSummationOrder(problems[idx],
                                       hardware,
                                       StreamKSettings{},
                                       sizeMapping.globalAccumulation,
                                       gsu,
                                       inputs.grouped[idx].Synchronizer);
        }

        std::vector<KernelInvocation> rv;
        auto                          h_args = KernelArguments(debug);
        if(hipHostMemory)
        {
            h_args.useExternalPointer(hipHostMemory, hipHostMemorySize);
        }
        h_args.reserve(32768, 8192);

        // if((sizeMapping.globalSplitU > 1 || sizeMapping.globalSplitU == -1) && sizeMapping.globalAccumulation != 2)
        // {
        //     if(debug)
        //         rv.push_back(generateBetaOnlyCallGroupedGemm<true>(problems, inputs));
        //     else
        //         rv.push_back(generateBetaOnlyCallGroupedGemm<false>(problems, inputs));
        // }

        if(debug)
            rv.push_back(generateSingleCallGroupedGemm<true>(problems, inputs, hardware, h_args));
        else
            rv.push_back(generateSingleCallGroupedGemm<false>(problems, inputs, hardware, h_args));

        if(sizeMapping.globalAccumulation == 2 && gsu > 1)
        {
            if(debug)
                rv.push_back(generateOutputConversionCallGroupedGemm<true>(
                    problems, inputs, hardware, h_args));
            else
                rv.push_back(generateOutputConversionCallGroupedGemm<false>(
                    problems, inputs, hardware, h_args));
        }

        if(debug)
        {
            std::cout << "Grouped gemm argsPtr kernels: " << std::endl;
            for(auto& kernel : rv)
            {
                std::cout << kernel.kernelName << std::endl;
            }
            std::cout << h_args;
        }

        if(hipHostMemory && hipHostMemorySize < h_args.size())
            throw std::runtime_error("Insufficient host memory size.");

        uint8_t*    d_args = (uint8_t*)inputs.ws;
        const void* tmpMem = hipHostMemory ? hipHostMemory : h_args.data();

        HIP_CHECK_EXC(hipMemcpyAsync(
            d_args, tmpMem, h_args.size() * sizeof(uint8_t), hipMemcpyHostToDevice, stream));

        return rv;
    }

    std::vector<KernelInvocation>
        ContractionSolution::solveGroupedGemmGPU(std::vector<Problem> const& problems,
                                                 GroupedInputs const&        inputs,
                                                 Hardware const&             hardware,
                                                 const void*                 dUA,
                                                 const void*                 workspace,
                                                 hipStream_t                 stream) const
    {
        if(!customKernel.postKernels.empty())
            throw std::runtime_error("Post kernels are not supported for grouped GEMM");
        if(!problemType.supportDeviceUserArguments)
        {
            throw std::runtime_error("Currently this solution does not support user args.");
        }

        auto gsu = problems[0].getParams().gsu() > 0 ? problems[0].getParams().gsu()
                                                     : calculateAutoGSU(problems[0], &hardware);

        if(!deviceScalarAlphaSupported(problems))
            throw std::runtime_error("Unsupported or mixed grouped device scalar alpha modes.");
        // The existing user-args conversion helper has no device-record reader.
        if(problems[0].getParams().deviceScalarAlpha() && gsu > 1)
            throw std::runtime_error(
                "Device scalar alpha with device user args requires GSU=1.");

        // Shares generateSingleCallGroupedGemm(), so the same arguments as in
        // solveGroupedGemm() apply.
        for(size_t idx = 0; idx < problems.size(); idx++)
            checkUniformSummationOrder(problems[idx],
                                       hardware,
                                       StreamKSettings{},
                                       sizeMapping.globalAccumulation,
                                       gsu,
                                       inputs.grouped[idx].Synchronizer);

        std::vector<KernelInvocation> rv;

        bool debug = Debug::Instance().printKernelArguments() || this->kernelArgsLog;

        // Here we only update the pointer
        int h_args = 1; // Dummy
        if(debug)
            rv.push_back(
                generateSingleCallGroupedGemm<true>(problems, inputs, hardware, h_args, dUA));
        else
            rv.push_back(
                generateSingleCallGroupedGemm<false>(problems, inputs, hardware, h_args, dUA));

        if((sizeMapping.globalAccumulation && gsu > 1) && (sizeMapping.globalAccumulation != 3))
        {
            if(debug)
                rv.push_back(
                    updateUserArgsOutputConversionCallGroupedGemm<true>(problems, dUA, workspace));
            else
                rv.push_back(
                    updateUserArgsOutputConversionCallGroupedGemm<false>(problems, dUA, workspace));
        }

        return rv;
    }

    // For Tensile debugging, will allocate and initialize DeviceUserArguments with the problems and inputs.
    std::vector<KernelInvocation>
        ContractionSolution::solveTensileGroupedGemmGPU(std::vector<Problem> const& problems,
                                                        GroupedInputs const&        inputs,
                                                        Hardware const&             hardware,
                                                        void**                      dUA,
                                                        void**                      dUAHost,
                                                        void*                       hipHostMemory,
                                                        size_t      hipHostMemorySize,
                                                        hipStream_t stream) const
    {
        calculateAutoGSU(problems[0], &hardware);
        // Allocate and copy data to dUA
        if(problems[0].activationType() == ActivationType::None
           || (problems[0].activationType() != ActivationType::None
               && problems[0].activationComputeType() == rocisa::DataType::Float))
        {
            auto requiredSize = sizeof(DeviceUserArguments<float>) * problems.size();
            static_cast<void>(hipHostMalloc(dUAHost, requiredSize, 0));
            setDeviceUserArgs(problems, inputs, (DeviceUserArguments<float>*)(*dUAHost));
            static_cast<void>(hipMalloc(dUA, requiredSize));
            static_cast<void>(hipMemcpy(*dUA, *dUAHost, requiredSize, hipMemcpyHostToDevice));
            static_cast<void>(hipDeviceSynchronize());
        }
        else
        {
            throw std::runtime_error("Unsupported Device memory type.");
        }

        return solveGroupedGemmGPU(problems, inputs, hardware, *dUA, inputs.ws, stream);
    }

    void ContractionSolution::relaseDeviceUserArgs(void* dUA, void* dUAHost)
    {
        static_cast<void>(hipFree(dUA));
        static_cast<void>(hipFree(dUAHost));
    }

    ContractionSolution::StaticPerformanceModel
        ContractionSolution::staticPerformanceModel(double M,
                                                    double N,
                                                    double K,
                                                    double NumBatches,
                                                    double MT0,
                                                    double MT1,
                                                    double NumCUs,
                                                    double TotalGranularity,
                                                    int    GlobalSplitU) const
    {
        StaticPerformanceModel spm;

        int beta      = (int)problemType.useBeta;
        int betaReads = 0, betaWrites = 0;
        if(GlobalSplitU == 1)
        {
            if(beta != 0.0)
                betaReads = 1.0;
        }
        else
        {
            if(beta == 0)
                betaWrites = 1; // zero output
            else if(beta != 1.0) // if 1.0, just atomic update output
            {
                // if not 1.0, read, scale, write, then atomic update in kernel
                betaReads  = 1; // initial read for scale
                betaWrites = 1; // writeback after scale
            }
        }

        auto aInfo = DataTypeInfo::Get(problemType.aType);
        auto bInfo = DataTypeInfo::Get(problemType.bType);
        auto cInfo = DataTypeInfo::Get(problemType.cType);
        auto dInfo = DataTypeInfo::Get(problemType.dType);

        spm.memReadBytesA = (NumBatches * M * N * K) * aInfo.elementSize / aInfo.packing / MT1;
        spm.memReadBytesB = (NumBatches * M * N * K) * bInfo.elementSize / bInfo.packing / MT0;
        spm.memReadBytesC = (NumBatches * M * N) * betaReads * cInfo.elementSize / cInfo.packing;

        if(GlobalSplitU == 1)
        {
            spm.memWriteBytesD = (NumBatches * M * N) * (1 + betaWrites) * dInfo.elementSize;
        }
        else
        {
            bool   hardwareAtomic   = false; // TODO-model
            double atomicOperations = hardwareAtomic ? 2 : 3; // read-mod-write or cas  //TODO-model
            double atomicCollisions = 1.0; // TODO-could be based on K, GSU
            spm.memWriteBytesD      = (NumBatches * M * N)
                                 * (betaWrites + atomicOperations * atomicCollisions)
                                 * dInfo.elementSize;
        }
        spm.memReadBytes   = spm.memReadBytesA + spm.memReadBytesB + spm.memReadBytesC;

        spm.memGlobalReads = spm.memReadBytesA * aInfo.packing / aInfo.elementSize
                             + spm.memReadBytesB * bInfo.packing / bInfo.elementSize
                             + spm.memReadBytesC * cInfo.packing / cInfo.elementSize;
        spm.memGlobalWrites = spm.memWriteBytesD / dInfo.elementSize;

        return spm;
    }

    bool ContractionSolution::checkInternalArgumentsSupport(ContractionProblem const& problem,
                                                            std::ostream&             stream,
                                                            bool                      debug) const
    {
        bool pass = true;

        if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(&problem))
        {
            if(!internalArgsSupport.gsu && gemmProblem->getParams().gsu() != 0)
            {
                if(debug)
                {
                    stream << "This solution does not support custom gsu." << std::endl;
                }
                pass = false;
            }
            if(!internalArgsSupport.wgm && gemmProblem->getParams().wgm() != 0)
            {
                if(debug)
                {
                    stream << "This solution does not support custom wgm." << std::endl;
                }
                pass = false;
            }
        }
        else if(auto groupedProblem = dynamic_cast<ContractionProblemGroupedGemm const*>(&problem))
        {
            // Tuning parameters are carried by each gemm of the group.
            bool customGsu = false;
            bool customWgm = false;
            for(auto const& gemm : groupedProblem->gemms)
            {
                customGsu = customGsu || gemm.getParams().gsu() != 0;
                customWgm = customWgm || gemm.getParams().wgm() != 0;
            }
            if(customGsu)
            {
                if(debug)
                {
                    stream << "Currently grouped gemm does not support custom arguments tuning."
                           << std::endl;
                }
                pass = false;
            }
            if(!internalArgsSupport.wgm && customWgm)
            {
                if(debug)
                {
                    stream << "This solution does not support custom wgm." << std::endl;
                }
                pass = false;
            }
        }
        else
        {
            pass = false;
            throw std::runtime_error("Failed to cast problem type.");
        }
        return pass;
    }

    size_t ContractionSolution::requiredWorkspaceSize(Problem const&  problem,
                                                      Hardware const& hardware) const
    {
        if(usesStreamKSpatialCluster())
            return resolveClusteredStreamKSettings(problem, hardware).workspaceBytes;
        if(sizeMapping.isPersistentDataParallel())
            return 0;
        size_t size = 0;
        // TODO: Pass GSU from problem and change value[2] to gsu if gsu != default value
        size_t gsu
            = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : sizeMapping.globalSplitU;

        // Tensile-generated kernels populate `customKernel` for codegen
        // metadata only; their workspace decisions still come from sizeMapping
        // (matches the legacy single-branch behavior on develop).  Some
        // handwritten kernels do not carry workspace metadata but can still be
        // selected for non-grouped GSU>1 multi-buffer runs.  Treat those as
        // SplitK for workspace sizing only; keep grouped GEMM on its existing
        // path to avoid changing grouped solution selection/host-arg sizing.
        bool useLegacyWorkspaceLogic = customKernel.name.empty() || customKernel.generated;
        bool inferSplitKWorkspaceForCustom = !useLegacyWorkspaceLogic
                                             && !problem.groupedGemm()
                                             && customKernel.workspaceType == CustomWorkspaceType::None
                                             && customKernel.workspaceSizePerElemC == 0
                                             && sizeMapping.globalAccumulation != 0
                                             && !sizeMapping.isStreamK();
        CustomWorkspaceType workspaceType = CustomWorkspaceType::None;
        if(useLegacyWorkspaceLogic)
        {
            if(sizeMapping.isStreamK() && sizeMapping.streamKAtomic == 0)
                workspaceType = CustomWorkspaceType::StreamKWithReduction;
            else
                workspaceType = CustomWorkspaceType::SplitK;
        }
        else if(inferSplitKWorkspaceForCustom)
            workspaceType = CustomWorkspaceType::SplitK;
        else
            workspaceType = customKernel.workspaceType;

        if(workspaceType == CustomWorkspaceType::StreamK || workspaceType == CustomWorkspaceType::StreamKWithReduction)
        {
            // SK doesn't care gsu
            if(gsu > 1)
            {
                std::cerr << "Warning: Stream-K Data Parallel does not support GSU > 1, "
                          << "setting GSU to 1." << std::endl;
                gsu = 1;
            }
            const bool streamKDP = Debug::Instance().useStreamKDataParrallel();
            const bool forceDPOnly = sizeMapping.isPersistentDataParallel();
            size_t tiles = 0;
            if (useLegacyWorkspaceLogic)
                tiles = problem.getNumTiles(sizeMapping, 1);
            else
            {
                dim3 dimTiles;
                calculateTiles(dimTiles, problem);
                tiles = dimTiles.x * dimTiles.y * dimTiles.z;
            }

            if(tiles > 0) // Grouped GEMM reports 0 tiles
            {
                const bool effectiveDynamic = (sizeMapping.hasHybridAssignment())
                                                  ? streamK5EffectiveDynamic(problem, hardware)
                                                  : false;
                const StreamK::Dynamic::KernelArguments dyn
                    = resolveStreamKDynamicSplit(problem, hardware, tiles, effectiveDynamic);
                // The dynamic path reserves one partial tile per part of a split
                // tile and none for whole tiles (see streamKDynamicSizesPartials()).
                if(streamKDynamicSizesPartials(effectiveDynamic))
                    return size + partialTileSize(dyn.partialSlots());
                auto reductionStrat = streamKLaunchReduction(
                    problem,
                    hardware,
                    StreamK::Dynamic::usesQueue(sizeMapping, effectiveDynamic) ? &dyn : nullptr);
                size_t skGrid = getPersistentGridImpl(*this,
                                              problem,
                                              hardware,
                                              tiles,
                                              reductionStrat,
                                              sizeMapping.hasHybridAssignment() ? &effectiveDynamic
                                                                       : nullptr);
                // A grid with fewer than two workgroups per tile cannot carry
                // parallel reduction. Reconcile with the SAME helper
                // resolveStreamKSettings() uses, on the same triple, so the
                // size reported here is the size the launch actually needs.
                reductionStrat = StreamK::reconcileReduction(reductionStrat, skGrid, tiles);
                // Same clamped value makeArgs() packs and the reserve-or-not
                // rule keys on.
                const size_t itersPerTile
                    = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));
                snapCustomParallelGrid(reductionStrat, skGrid, tiles, itersPerTile);
                // Get space required for partial tiles=
                if(reductionStrat == origami::reduction_t::parallel)
                {
                    // The resolved grid already includes the batch count. Reuse
                    // the split-reduction sizing rules for bias, amaxD and custom
                    // metadata, but do not multiply the partial tiles by batch again.
                    size_t idealWorkspace
                        = requiredWorkspaceSizeForSplitTiles(problem, skGrid / tiles, skGrid);
                    if(idealWorkspace <= problem.workspaceSize())
                        size += idealWorkspace;
                }
                else if(StreamK::straddlesTiles(itersPerTile, skGrid, tiles) && !streamKDP
                        && !forceDPOnly
                        && !streamKUniformOrderDataParallel(
                            problem, hardware, tiles, skGrid, &effectiveDynamic)
                        && !customDataParallelClamp(reductionStrat))
                {
                    // The workspace holds the partial tiles only. The per-XCD
                    // work-queue counters live at the base of the flag buffer
                    // (AddressFlags), not here, so they need no room in it.
                    size_t idealWorkspace = partialTileSize(skGrid);
                    // If given workspace is less than ideal, we can fall back to DP mode
                    // Performance will likely be lower, but the kernel can run if workspace is unavailable
                    if(idealWorkspace <= problem.workspaceSize())
                        size += idealWorkspace;
                }
            }
        }
        else if(workspaceType == CustomWorkspaceType::RocRollerStreamK)
        {
            // One partial tile per workgroup, reserved unconditionally: unlike
            // Tensile's Stream-K, rocRoller emits partials whenever tiles >=
            // grid, so there is no `tiles % grid` exemption to test. The grid
            // comes from the same helper the launch uses.
            size += sizeMapping.macroTile.x * sizeMapping.macroTile.y
                    * sizeMapping.workspaceSizePerElemC
                    * rocRollerStreamKGrid(problem, hardware);
        }
        else if(workspaceType == CustomWorkspaceType::TilesKPartials)
        {
            dim3 tiles;
            calculateTiles(tiles, problem);
            size += size_t(customKernel.macrotile.x) * customKernel.macrotile.y
                    * customKernel.workspaceSizePerElemC * tiles.x * tiles.y * tiles.z
                    * customTilesK(problem);
        }
        else if(workspaceType == CustomWorkspaceType::SplitK)
        {
            // TODO: Pass GSU from problem and change value[2] to gsu if gsu != default value
            size_t gsu = problem.getParams().gsu() > 0 ? problem.getParams().gsu()
                                                       : calculateAutoGSU(problem, &hardware);
            size += requiredWorkspaceSizeGsu(problem, hardware, gsu);
        }
        return size;
    }

    size_t ContractionSolution::requiredWorkspaceSizeGsu(Problem const&  problem,
                                                         Hardware const& hardware,
                                                         size_t          gsu) const
    {
        const size_t batch = problem.d().sizes()[2];
        const size_t tiles = problem.getNumTiles(sizeMapping, gsu) * batch;
        return requiredWorkspaceSizeForSplitTiles(problem, gsu, tiles);
    }

    size_t ContractionSolution::requiredWorkspaceSizeForSplitTiles(Problem const& problem,
                                                                  size_t         gsu,
                                                                  size_t         tiles) const
    {
        size_t size = 0;

        size_t gsuMultiplier = gsu > 1 ? gsu : 0;
        size_t tileSize      = 0;
        size_t workspaceSizePerElemBias = 0;
        bool inferWorkspaceSizeForCustom = !problem.groupedGemm()
                                           && !customKernel.name.empty()
                                           && !customKernel.generated
                                           && customKernel.workspaceType == CustomWorkspaceType::None
                                           && customKernel.workspaceSizePerElemC == 0
                                           && sizeMapping.globalAccumulation != 0
                                           && !sizeMapping.isStreamK();
        if(inferWorkspaceSizeForCustom)
        {
            tileSize = customKernel.macrotile.x * customKernel.macrotile.y
                       * problem.computeTypeElementSize();
            workspaceSizePerElemBias = 0;
        }
        // Generated kernels still rely on sizeMapping for workspace sizing.
        else if(customKernel.name.empty() || customKernel.generated)
        {
            tileSize = sizeMapping.macroTile.x * sizeMapping.macroTile.y * sizeMapping.workspaceSizePerElemC;
            workspaceSizePerElemBias = sizeMapping.workspaceSizePerElemBias;
        }
        else
        {
            tileSize = customKernel.macrotile.x * customKernel.macrotile.y * customKernel.workspaceSizePerElemC;
            workspaceSizePerElemBias = customKernel.workspaceSizePerElemBias;
        }
        size_t bufSize = gsu > 1 ? tiles * tileSize : 0;
        size += bufSize;

        if(problemType.useGradient && problemType.useBias
           && problem.getParams().biasEnum() != rocisa::DataType::None)
        {
            if(problem.biasSrc() == ContractionProblemGemm::TENSOR::A)
            {
                size += problem.freeSizeA(0) * workspaceSizePerElemBias * gsuMultiplier;
            }
            else if(problem.biasSrc() == ContractionProblemGemm::TENSOR::B)
            {
                size += problem.freeSizeB(0) * workspaceSizePerElemBias * gsuMultiplier;
            }
            else if(problem.biasSrc() == ContractionProblemGemm::TENSOR::D && (gsuMultiplier == 0))
            {
                size += problem.d().totalLogicalElements() * problem.computeTypeElementSize() * gsu;
            }
        }

        // workspace for amaxD
        if(problemType.outputAmaxD)
        {
            // TODO custom kernel support for AmaxD
            auto numWGS = getNumWorkGroups(problem, sizeMapping);
            size += multiplyElementSize(numWGS, problem.amaxd().elementBytes());
        }

        return size;
    }

    size_t
        ContractionSolution::requiredWorkspaceSizeGroupedGemm(std::vector<Problem> const& problems,
                                                              Hardware const& hardware) const
    {
        size_t sizeInByte = 0;

        for(int i = 0; i < problems.size(); i++)
        {
            auto problem = problems[i];
            sizeInByte += requiredWorkspaceSize(problem, hardware);
        }
        ContractionGroupedInputs inputs;
        for(int i = 0; i < problems.size(); i++)
        {
            ContractionInputs unit;
            inputs.grouped.push_back(unit);
        }
        auto h_args = KernelArgumentsCounter();
        generateSingleCallGroupedGemm<false>(problems, inputs, hardware, h_args);
        if(sizeMapping.globalAccumulation)
            generateOutputConversionCallGroupedGemm<false>(problems, inputs, hardware, h_args);
        sizeInByte += h_args.size();
        return sizeInByte;
    }

    size_t ContractionSolution::requiredHostSizeGroupedGemmSingle(Problem const&  problem,
                                                                  Hardware const& hardware) const
    {
        if(!problemType.groupedGemm)
            return 0;

        std::vector<Problem> tmpProblem;
        tmpProblem.emplace_back(problem);
        ContractionGroupedInputs inputs;
        for(int i = 0; i < tmpProblem.size(); i++)
        {
            ContractionInputs unit;
            inputs.grouped.push_back(unit);
        }
        auto h_args = KernelArgumentsCounter();
        generateSingleCallGroupedGemm<false>(tmpProblem, inputs, hardware, h_args);
        if(sizeMapping.globalAccumulation)
            generateOutputConversionCallGroupedGemm<false>(tmpProblem, inputs, hardware, h_args);
        return h_args.size();
    }

    size_t ContractionSolution::requiredSynchronizerSize(Problem const&  problem,
                                                         Hardware const& hardware) const
    {
        if(sizeMapping.globalAccumulation == 3)
        {
            size_t batch = problem.d().sizes()[2];
            size_t tiles = problem.getNumTiles(sizeMapping, 1) * batch;
            return tiles * sizeMapping.synchronizerSizePerWG * sizeof(int);
        }
        return 0;
    }

    namespace
    {
        // Forward declaration: defined with the other uniform-summation-order Stream-K
        // helpers later in this file. getSKReduction consults it when deciding
        // whether parallel remains eligible under uniform summation order, and
        // wants only the yes/no, so obstacleToken defaults to unrequested.
        std::string streamKUniformSummationOrderObstacle(
            ContractionSolution const&              solution,
            ContractionSolution::Problem const&     problem,
            char const**                            obstacleToken = nullptr);
    } // namespace

    origami::reduction_t ContractionSolution::getSKReduction(Problem const&  problem,
                                                             Hardware const& hardware) const
    {
        if(usesStreamKSpatialCluster()
           && (handwrittenCustomKernel()
               || problemType.sparse || problemType.useGradient || sizeMapping.useSubtileImpl
               || problemType.useInitialStridesCD
               || problem.batchMode() != ContractionProblemGemm::BATCHMODE::STRIDED))
            return origami::reduction_t::tree;
        if(sizeMapping.isPersistentDataParallel())
            return origami::reduction_t::none;
        auto reductionStrat = origami::reduction_t::tree;

        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
        assert(pAMDGPU != nullptr && pAMDGPU->computeUnitCount != 0);

        // Handwritten custom kernels use single-kernel (tree) reduction unless
        // they declare parallel, which a streamKReduce post kernel completes.
        // Tensile-generated kernels also set customKernel.name, with generated=true,
        // and still go through origami reduction selection.
        if(handwrittenCustomKernel() && !customKernelReduces(CustomReductionMode::Parallel))
        {
            reductionStrat = origami::reduction_t::tree;
        }
        else
        {
            if(static_cast<origami::grid_selection_t>(pAMDGPU->persistentDynamicGrid)
               != origami::grid_selection_t::k_split_aware)
            {
                return reductionStrat;
            }

            size_t x     = 1;
            size_t y     = 1;
            size_t z     = 1;
            size_t batch = 1;
            for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
            {
                x *= problem.freeSizeA(i);
            }
            for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
            {
                y *= problem.freeSizeB(i);
            }
            for(size_t i = 0; i < problem.boundIndices().size(); ++i)
            {
                z *= problem.boundSize(i);
            }
            for(size_t i = 0; i < problem.batchIndices().size(); ++i)
            {
                batch *= problem.batchSize(i);
            }
            hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
            TENSILE_ASSERT_EXC(hipAMDGPU != nullptr);
            TENSILE_ASSERT_EXC(hipAMDGPU->analyticalHardware != nullptr);

            origami::problem_t origami_problem = {
                .size  = {x, y, z},
                .batch = batch,
                // CU budget hint; 0 = use all CUs.
                .num_cus = static_cast<size_t>(problem.getParams().smCountTarget()),
            };
            origami::config_t origami_config = {
                .mt                       = {static_cast<size_t>(sizeMapping.macroTile.x),
                                             static_cast<size_t>(sizeMapping.macroTile.y),
                                             static_cast<size_t>(sizeMapping.depthU)},
                .tree_split_needs_divisor = customTreeSplitNeedsDivisor(),
            };

            reductionStrat = origami::streamk::select_reduction(
                origami_problem,
                *(hipAMDGPU->analyticalHardware),
                origami_config,
                static_cast<origami::grid_selection_t>(pAMDGPU->persistentDynamicGrid));
        }

        // Under USO + static two-tile packing, admit origami's parallel
        // reduction when the launch is eligible (non-atomic and no static
        // obstacles). Final grid / F checks run at the launch gate once
        // getPersistentGridImpl has sized the grid. Otherwise refuse parallel and
        // force tree so query (requiredWorkspaceSize) and launch (solve)
        // stay on the steered tree path. Mirror the gate's
        // staticTwoTilePacking predicate.
        if(problem.getParams().uniformSummationOrder() != 0)
        {
            const bool effectiveDynamic
                = (sizeMapping.hasHybridAssignment()) ? streamK5EffectiveDynamic(problem, hardware)
                                             : false;
            const bool staticTwoTilePacking
                = (sizeMapping.hasStaticAssignment())
                  || (sizeMapping.hasHybridAssignment() && !effectiveDynamic);
            if(staticTwoTilePacking)
            {
                const bool keepParallel
                    = reductionStrat == origami::reduction_t::parallel
                      && sizeMapping.streamKAtomic == 0
                      && streamKUniformSummationOrderObstacle(
                             *this, problem)
                             .empty();
                if(!keepParallel)
                    reductionStrat = origami::reduction_t::tree;
            }
        }

        return reductionStrat;
    }

    bool ContractionSolution::streamK5EffectiveDynamic(Problem const&  problem,
                                                       Hardware const& hardware) const
    {
        bool        effectiveDynamic = false;
        const char* reasonStr        = "default";

        const int sk5DebugMode = Debug::Instance().streamK5ForceMode();
        if(sk5DebugMode == 0)
        {
            effectiveDynamic = false;
            reasonStr        = "force-env";
        }
        else if(sk5DebugMode == 1)
        {
            effectiveDynamic = true;
            reasonStr        = "force-env";
        }
        else
        {
            // -1 (or any non 0/1) -> respect the API attribute and run the
            // original requested-mode logic.
            bool      runHeuristic  = false;
            const int requestedMode = problem.getParams().streamKTileSchedulingMode();
            switch(requestedMode)
            {
            case 1: // ON -> dynamic (SK4) path
                effectiveDynamic = true;
                reasonStr        = "api-on";
                break;
            case 0: // OFF -> static (SK3) unless sm_count_target engages heuristic
                if(problem.getParams().smCountTarget() <= 0)
                {
                    effectiveDynamic = false;
                    reasonStr        = "api-off-static";
                }
                else
                {
                    runHeuristic = true;
                    reasonStr    = "api-off-heuristic";
                }
                break;
            case 2: // AUTO -> origami hybrid-mode heuristic
                runHeuristic = true;
                reasonStr    = "api-auto-heuristic";
                break;
            default:
                effectiveDynamic = false;
                reasonStr        = "default";
                break;
            }

            if(runHeuristic)
            {
                size_t x = 1, y = 1, z = 1, batchSz = 1;
                for(size_t i = 0; i < problem.freeIndicesA().size(); ++i)
                    x *= problem.freeSizeA(i);
                for(size_t i = 0; i < problem.freeIndicesB().size(); ++i)
                    y *= problem.freeSizeB(i);
                for(size_t i = 0; i < problem.boundIndices().size(); ++i)
                    z *= problem.boundSize(i);
                for(size_t i = 0; i < problem.batchIndices().size(); ++i)
                    batchSz *= problem.batchSize(i);

                origami::problem_t origami_problem = {
                    .size  = {x, y, z},
                    .batch = batchSz,
                    // CU budget hint; 0 = use all CUs.
                    .num_cus            = static_cast<size_t>(problem.getParams().smCountTarget()),
                    .contention_unknown = problem.getParams().cuContentionUnknown(),
                };
                origami::config_t origami_config = {
                    .mt = {static_cast<size_t>(sizeMapping.macroTile.x),
                           static_cast<size_t>(sizeMapping.macroTile.y),
                           static_cast<size_t>(sizeMapping.depthU)},
                    .occupancy = std::max(sizeMapping.CUOccupancy, static_cast<int>(1)),
                };

                hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
                TENSILE_ASSERT_EXC(hipAMDGPU != nullptr);
                TENSILE_ASSERT_EXC(hipAMDGPU->analyticalHardware != nullptr);
                const auto autoMode = origami::streamk::select_hybrid_mode(
                    origami_problem,
                    *(hipAMDGPU->analyticalHardware),
                    origami_config,
                    static_cast<size_t>(problem.getParams().smCountTarget()));
                effectiveDynamic = autoMode == origami::hybrid_mode_t::dynamic;
            }
        }

        if(Debug::Instance().printStreamKModeSelection())
        {
            const int   forceMode = Debug::Instance().streamK5ForceMode();
            const int   requested = problem.getParams().streamKTileSchedulingMode();
            const int   smCount   = problem.getParams().smCountTarget();
            const char* reqStr
                = (requested == 0 ? "OFF" : requested == 1 ? "ON" : requested == 2 ? "AUTO" : "?");
            std::cerr << "TensileLite::DEBUG: SK5 hybrid mode for kernel '" << this->kernelName
                      << "': requested=" << reqStr << " forceEnv=" << forceMode
                      << " smCountTarget=" << smCount << " reason=" << reasonStr << " -> effective="
                      << (effectiveDynamic ? "dynamic(SK4/work-queue)" : "static(SK3/static-tile)")
                      << "\n";
        }

        return effectiveDynamic;
    }

    bool ContractionSolution::streamKDynamicQueueSupported(Problem const&  problem,
                                                           Hardware const& hardware) const
    {
        // Only StreamK solutions can ever take the dynamic-queue / work-stealing
        // path; everything else (SK3-static, non-StreamK) is always selectable.
        if(!sizeMapping.hasDynamicAssignment() && !sizeMapping.hasHybridAssignment())
            return true;

        // Fast/common path: on hardware whose runtime XCD count is a power of
        // two AND equals the baked per-XCD queue count, the fixed queue masking
        // is valid, so nothing is excluded. Unknown hardware (missing analytical
        // info / no baked count) is treated as UNSUPPORTED by the predicate, so
        // it falls through to the reject-and-continue path below rather than
        // being kept. Checked before streamK5EffectiveDynamic() so the mainline
        // gfx942(MI300X)/gfx950 path stays cheap.
        if(!StreamK::Dynamic::queueUnsupported(hardware))
            return true;

        // Runtime XCD count is not a power of two or does not equal the baked
        // per-XCD queue count. Only the dynamic-queue sub-path is affected: an
        // SK5 solution that resolves to the static (SK3) sub-path for this
        // problem stays valid and selectable.
        const bool dynamicQueue
            = (sizeMapping.hasDynamicAssignment())
              || (sizeMapping.hasHybridAssignment() && streamK5EffectiveDynamic(problem, hardware));
        if(!dynamicQueue)
            return true;

        // Reject-and-continue: exclude this dynamic-queue / work-stealing
        // solution from selection (return false) and warn the user ONCE so they
        // are informed rather than silently degraded to tree reduction. Because
        // this is a selection-time predicate, other solutions (SK3-static,
        // non-StreamK) remain available to serve the GEMM.
        StreamK::Dynamic::warnQueueUnsupportedOnce(hardware);
        return false;
    }

    bool ContractionSolution::handwrittenCustomKernel() const
    {
        return !customKernel.name.empty() && !customKernel.generated;
    }

    bool ContractionSolution::streamKUniformOrderDataParallel(Problem const&  problem,
                                                              Hardware const& hardware,
                                                              size_t          tiles,
                                                              size_t          grid,
                                                              bool const* effectiveDynamicHint) const
    {
        // Cheap arithmetic first, so most launches never resolve the sub-mode.
        if(!StreamK::Static::uniformOrderDataParallel(
               problem.getParams().uniformSummationOrder() != 0, tiles, grid))
            return false;
        // Only the generated static two-tile kernel is known to run skTiles = 0 as
        // a whole-tile loop; atomic fixup is refused under uniform summation order
        // anyway.
        if(!sizeMapping.isStreamK() || sizeMapping.streamKAtomic != 0
           || usesStreamKSpatialCluster() || handwrittenCustomKernel())
            return false;
        if(sizeMapping.hasStaticAssignment())
            return true;
        if(!sizeMapping.hasHybridAssignment())
            return false;
        const bool effectiveDynamic = effectiveDynamicHint != nullptr
                                          ? *effectiveDynamicHint
                                          : streamK5EffectiveDynamic(problem, hardware);
        return !effectiveDynamic;
    }

    bool ContractionSolution::usesRocRollerStreamK() const
    {
        if(!handwrittenCustomKernel())
            return false;
        if(customKernel.grid.x == CustomGridSize::RocRollerStreamKGrid
           || customKernel.grid.y == CustomGridSize::RocRollerStreamKGrid
           || customKernel.grid.z == CustomGridSize::RocRollerStreamKGrid
           || customKernel.workspaceType == CustomWorkspaceType::RocRollerStreamK)
            return true;
        return std::any_of(customKernel.args.begin(), customKernel.args.end(), [](auto const& arg) {
            return isRocRollerStreamKArg(arg.semantic);
        });
    }

    bool ContractionSolution::customKernelReduces(CustomReductionMode mode) const
    {
        return std::find(customKernel.streamKReductions.begin(),
                         customKernel.streamKReductions.end(),
                         mode)
               != customKernel.streamKReductions.end();
    }

    // Only matters for kernels that also complete parallel reduction. The
    // divisor is the uniform-summation-order tree split F | itersPerTile.
    bool ContractionSolution::customTreeSplitNeedsDivisor() const
    {
        return handwrittenCustomKernel() && customKernelReduces(CustomReductionMode::Parallel)
               && !internalArgsSupport.perTileExtraIters;
    }

    bool ContractionSolution::customDataParallelClamp(origami::reduction_t reduction) const
    {
        return handwrittenCustomKernel() && !customKernelReduces(CustomReductionMode::Tree)
               && reduction != origami::reduction_t::parallel;
    }

    void ContractionSolution::snapCustomParallelGrid(origami::reduction_t& reduction,
                                                     size_t&               grid,
                                                     size_t                tiles,
                                                     size_t                itersPerTile) const
    {
        if(!handwrittenCustomKernel() || reduction != origami::reduction_t::parallel || tiles == 0)
            return;
        const size_t split = grid / tiles;
        const size_t units
            = StreamK::paddedItersPerTile(itersPerTile, skKGranularity()) / skKGranularity();
        if(split > units)
            reduction = origami::reduction_t::tree;
        else
            grid = split * tiles;
    }

    StreamKSettings ContractionSolution::resolveClusteredStreamKSettings(
        Problem const& problem, Hardware const& hardware) const
    {
        validatePersistentLoopArgs();
        if(problem.groupedGemm())
            throw std::runtime_error("StreamK cluster multicast does not support grouped GEMM");
        auto const* gpu = dynamic_cast<AMDGPU const*>(&hardware);
        if(gpu == nullptr || gpu->computeUnitCount == 0)
            throw std::runtime_error("StreamK cluster multicast requires AMDGPU hardware");

        StreamKSettings launch;
        launch.tileProcessingStrategy = TileProcessingStrategy::StreamK;
        launch.workAssignment = StreamK::WorkAssignment::StaticGrid;
        launch.effectiveWorkAssignment = StreamK::WorkAssignment::StaticGrid;
        launch.argsVersion = 2;
        launch.reduction = getSKReduction(problem, hardware);
        launch.smCountTarget = problem.getParams().smCountTarget();
        auto& cluster = launch.clusterSchedule;
        cluster.enabled = true;
        const auto geometry = spatialClusterGeometry(*this, problem);
        launch.totalTiles = geometry.totalTiles;
        checkPersistentArgument(launch.totalTiles);
        cluster.clusterSize = geometry.clusterSize;
        cluster.blocksM = geometry.blocks.x;
        cluster.blocksN = geometry.blocks.y;
        cluster.blocks = geometry.totalBlocks;
        size_t k = 1;
        for(size_t i = 0; i < problem.boundIndices().size(); ++i)
            k = checkedMultiply(k, problem.boundSize(i));
        checkPersistentArgument(k);
        const size_t iters = std::max(size_t{1}, divideUp(k, sizeMapping.depthU));
        checkPersistentArgument(iters);
        cluster.itersPerTile = static_cast<uint32_t>(iters);
        const size_t totalIters = checkedMultiply(cluster.blocks, iters);
        checkPersistentArgument(totalIters);
        if(cluster.blocks == 0)
        {
            launch.reduction = origami::reduction_t::tree;
            cluster.wholeBlocksOnly = true;
            cluster.fallbackReason = "empty-output";
            return launch;
        }

        // The existing predictor consumes physical tiles/CUs and returns a
        // physical workgroup budget. Convert once, before partitioning blocks.
        launch.selectedGrid = getPersistentGridImpl(*this, problem, hardware,
            launch.totalTiles, launch.reduction, nullptr,
            &cluster.fixedGridUsed, nullptr, nullptr, nullptr);
        // A whole-tile grid has no inter-cluster reduction dependencies. Keep
        // that decision before applying residency limits for cooperative splits,
        // padding boundary blocks so every cluster has all of its peers.
        const bool wholeTileGrid = launch.selectedGrid == launch.totalTiles;
        size_t physicalBudget = wholeTileGrid
            ? checkedMultiply(cluster.blocks, cluster.clusterSize) : launch.selectedGrid;
        if(!cluster.fixedGridUsed && launch.reduction == origami::reduction_t::parallel
           && launch.selectedGrid > launch.totalTiles)
        {
            // The predictor's uniform split count applies to real tiles. Pad
            // each split to complete spatial blocks so out-of-bounds peers do
            // not consume the useful K parallelism it selected. Physical grid
            // and workspace limits below still bound the padded launch.
            const size_t splits = std::min(launch.selectedGrid / launch.totalTiles, iters);
            physicalBudget = checkedMultiply(
                checkedMultiply(cluster.blocks, cluster.clusterSize), splits);
        }
        else if(!cluster.fixedGridUsed && launch.selectedGrid > launch.totalTiles)
        {
            // A tree predictor asking for K splits already has enough useful
            // workers for every real tile. Padding must not serialize whole
            // spatial blocks; preserve at least that independent parallelism.
            physicalBudget = std::max(physicalBudget,
                checkedMultiply(cluster.blocks, cluster.clusterSize));
        }
        const size_t threads = checkedMultiply(
            checkedMultiply(sizeMapping.workGroupSize.x, sizeMapping.workGroupSize.y),
            sizeMapping.workGroupSize.z);
        if(threads == 0)
            throw std::runtime_error("StreamK cluster multicast has an empty workgroup");
        const size_t residentBudget = checkedMultiply(
            static_cast<size_t>(gpu->computeUnitCount),
            static_cast<size_t>(std::max(sizeMapping.CUOccupancy, 1)));
        const size_t launchLimit = std::numeric_limits<uint32_t>::max() / threads;
        // Whole blocks neither publish partials nor use synchronizer entries.
        const size_t maxPhysical = wholeTileGrid ? launchLimit
            : std::min({launchLimit, size_t{StreamKFlagElements}, residentBudget});
        if(maxPhysical < cluster.clusterSize)
            throw std::runtime_error("StreamK cluster cannot fit the physical grid limits");
        physicalBudget = std::max(physicalBudget, cluster.clusterSize);
        launch.grid = std::min({physicalBudget / cluster.clusterSize,
                                maxPhysical / cluster.clusterSize, totalIters});
        cluster.gridBeforeFallback = launch.grid;
        launch.clusterGridClamp = checkedMultiply(launch.grid, cluster.clusterSize) != launch.selectedGrid;

        auto wholeBlocks = [&](char const* reason) {
            launch.reduction = origami::reduction_t::tree;
            cluster.wholeBlocksOnly = true;
            cluster.fallbackReason = reason;
            // Whole-block persistent scheduling needs no more workers than blocks.
            launch.grid = std::min(launch.grid, cluster.blocks);
            cluster.split = {};
        };
        // One logical worker owns one K interval of one spatial block. All
        // peers use the same split index and store at their real output
        // coordinates in [split][batch][N][M], as the conversion kernel expects.
        if(launch.reduction == origami::reduction_t::parallel && k != 0
           && !Debug::Instance().useStreamKDataParrallel())
        {
            const size_t factor = std::min(launch.grid / cluster.blocks, iters);
            if(factor >= 2)
            {
                launch.grid = checkedMultiply(cluster.blocks, factor);
                const size_t outputBytes = checkedMultiply(
                    problem.d().totalLogicalElements(), problem.computeTypeElementSize());
                cluster.idealWorkspaceBytes = checkedMultiply(outputBytes, factor);
                if(cluster.idealWorkspaceBytes <= problem.workspaceSize())
                {
                    cluster.parallelSplits = static_cast<uint32_t>(factor);
                    cluster.partialSlots = checkedMultiply(launch.totalTiles, factor);
                    launch.workspaceBytes = cluster.idealWorkspaceBytes;
                    cluster.physicalGrid = checkedMultiply(launch.grid, cluster.clusterSize);
                    return launch;
                }
                cluster.workspaceFallback = true;
                wholeBlocks("insufficient-workspace");
                cluster.physicalGrid = checkedMultiply(launch.grid, cluster.clusterSize);
                return launch;
            }
            // No uniform split fits: use the existing clustered tree schedule.
            launch.reduction = origami::reduction_t::tree;
        }
        if(k == 0)
            wholeBlocks("zero-k");
        else if(Debug::Instance().useStreamKDataParrallel())
            wholeBlocks("debug-data-parallel");
        else if(wholeTileGrid)
            wholeBlocks("whole-blocks");
        else
        {
            // Saturate the debug full-tile multiplier before the legacy helper's
            // uint32_t narrowing; values above this already select all blocks.
            const int fullTiles = static_cast<int>(std::min(
                static_cast<size_t>(std::max(gpu->skFullTiles, 0)), cluster.blocks / launch.grid));
            cluster.split = StreamK::Static::computeSplit(
                cluster.blocks, iters, launch.grid, fullTiles, false, skKGranularity());
            if(problem.getParams().uniformSummationOrder()
               && !StreamK::Static::isRowUniform(cluster.split,
                                                 cluster.blocks,
                                                 iters,
                                                 launch.grid,
                                                 internalArgsSupport.perTileExtraIters,
                                                 true,
                                                 skKGranularity()))
            {
                // Scheduling and fixup retain ABI2's global first-E mapping.
                // Equal chunks of every spatial block have the same reduction
                // order for every real peer, including ragged boundary blocks.
                size_t factor = launch.grid / cluster.blocks;
                while(factor >= 2 && (iters % factor != 0 || iters / factor < 8))
                    --factor;
                if(factor >= 2)
                {
                    launch.grid = checkedMultiply(cluster.blocks, factor);
                    cluster.split = StreamK::Static::computeSplit(
                        cluster.blocks, iters, launch.grid, 0, false, skKGranularity());
                }
                else
                    wholeBlocks("uniform-whole-blocks");
            }
            const bool hasPartials = cluster.split.extraIters != 0
                                    || cluster.split.args.itersPerWG % iters != 0;
            if(!hasPartials)
                wholeBlocks("whole-blocks");
            else if(iters >= (size_t{1} << 16)
                    || cluster.split.args.itersPerWG >= (size_t{1} << 16)
                    || totalIters >= (size_t{1} << 24))
            {
                cluster.treeBoundsFallback = true;
                wholeBlocks("tree-arithmetic-bounds");
            }
            else
            {
                const size_t slots = checkedMultiply(launch.grid, cluster.clusterSize);
                const size_t tileBytes = checkedMultiply(
                    checkedMultiply(sizeMapping.macroTile.x, sizeMapping.macroTile.y),
                    sizeMapping.workspaceSizePerElemC);
                if(tileBytes == 0)
                    throw std::runtime_error("StreamK cluster partials require workspace element bytes");
                cluster.idealWorkspaceBytes = checkedMultiply(slots, tileBytes);
                if(cluster.idealWorkspaceBytes > problem.workspaceSize())
                {
                    cluster.workspaceFallback = true;
                    wholeBlocks("insufficient-workspace");
                }
                else
                {
                    cluster.partialSlots = slots;
                    cluster.flagEntries = slots;
                    launch.workspaceBytes = cluster.idealWorkspaceBytes;
                }
            }
        }
        cluster.physicalGrid = checkedMultiply(launch.grid, cluster.clusterSize);
        return launch;
    }

    StreamKSettings ContractionSolution::resolveStreamKSettings(Problem const&  problem,
                                                                Hardware const& hardware,
                                                                bool const* effectiveDynamicHint) const
    {
        if(usesStreamKSpatialCluster())
            return resolveClusteredStreamKSettings(problem, hardware);
        StreamKSettings sk;
        const bool customStreamK
            = customKernel.workspaceType == CustomWorkspaceType::StreamK
              || customKernel.workspaceType == CustomWorkspaceType::StreamKWithReduction;
        // Handwritten custom kernels advertise Stream-K via workspaceType, not
        // sizeMapping's execution policy. Without this, solve() enters the Stream-K path
        // (customStreamK) then this helper returns grid=0 and hipLaunch fails
        // with numWorkGroups=(0,1,1).
        if(!sizeMapping.isStreamK() && !customStreamK)
            return sk;

        size_t tiles = 0;
        if(handwrittenCustomKernel())
        {
            dim3 dimTiles;
            calculateTiles(dimTiles, problem);
            tiles = dimTiles.x * dimTiles.y * dimTiles.z;
        }
        else
            tiles = problem.getNumTiles(sizeMapping, 1);

        // Take the caller's already-resolved sub-mode when offered: resolving it
        // is not free (see the note in getPersistentGridImpl), and solve() has it.
        const bool effectiveDynamic
            = (sizeMapping.hasHybridAssignment())
                  ? (effectiveDynamicHint != nullptr ? *effectiveDynamicHint
                                                     : streamK5EffectiveDynamic(problem, hardware))
                  : false;

        sk.tileProcessingStrategy = TileProcessingStrategy::StreamK;
        sk.workAssignment = sizeMapping.workAssignment;
        sk.effectiveWorkAssignment = sizeMapping.hasDynamicAssignment() || effectiveDynamic
                                        ? StreamK::WorkAssignment::DynamicWorkQueue : StreamK::WorkAssignment::StaticGrid;
        sk.totalTiles = tiles;
        sk.argsVersion = internalArgsSupport.persistentLoopArgsVersion;

        if(StreamK::Dynamic::usesQueue(sizeMapping, effectiveDynamic))
            sk.dynamicSplit = streamKDynamicDecomposition(problem, hardware, tiles);
        sk.reduction = streamKLaunchReduction(
            problem, hardware, sk.dynamicSplit ? &*sk.dynamicSplit : nullptr);
        sk.smCountTarget             = problem.getParams().smCountTarget();
        sk.grid = getPersistentGridImpl(*this,
                                problem,
                                hardware,
                                tiles,
                                sk.reduction,
                                sizeMapping.hasHybridAssignment() ? &effectiveDynamic : nullptr,
                                nullptr, nullptr, &sk.clusterGridClamp, &sk.selectedGrid,
                                sk.dynamicSplit ? &*sk.dynamicSplit : nullptr);
        // The dynamic path reserves one partial tile per part of a split tile and
        // none for whole tiles, so it never falls back to grid = tiles (see
        // streamKDynamicSizesPartials()).
        if(streamKDynamicSizesPartials(effectiveDynamic))
        {
            sk.workspaceBytes = partialTileSize(sk.dynamicSplit->partialSlots());
            return sk;
        }

        // Same reconciliation, same helper, same triple as
        // requiredWorkspaceSize(). Must run before the workspace-fit fallback
        // below so that fallback sees the reduction the launch will use.
        sk.reduction = StreamK::reconcileReduction(sk.reduction, sk.grid, tiles);

        const bool streamKDP   = Debug::Instance().useStreamKDataParrallel();
        const bool forceDPOnly = sizeMapping.isPersistentDataParallel();
        // An all-data-parallel uniform-summation-order launch has no partial
        // tiles, so it neither reserves partials nor falls back to grid = tiles.
        const bool uniformOrderDP = streamKUniformOrderDataParallel(
            problem, hardware, tiles, sk.grid, &effectiveDynamic);
        const size_t itersPerTile
            = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));
        // Same snap as requiredWorkspaceSize(), before sizing and packing.
        snapCustomParallelGrid(sk.reduction, sk.grid, tiles, itersPerTile);
        // Handwritten partials use the custom macrotile, as requiredWorkspaceSize() does.
        auto customParallelWorkspace
            = [&] { return requiredWorkspaceSizeForSplitTiles(problem, sk.grid / tiles, sk.grid); };
        const bool customParallel
            = handwrittenCustomKernel() && sk.reduction == origami::reduction_t::parallel;
        if(sk.grid > 0
           && (sk.reduction == origami::reduction_t::parallel
               || (StreamK::straddlesTiles(itersPerTile, sk.grid, tiles) && !streamKDP
                   && !forceDPOnly && !uniformOrderDP)))
        {
            // The workspace holds the partial tiles only. The per-XCD work-queue
            // counters live at the base of the flag buffer (AddressFlags), not
            // here, so they need no room in it: the kernel builds SrdWS solely
            // from AddressWS (computeWorkspaceSrd() in StreamK.py) while the
            // queue counters are addressed off AddressFlags (layout documented
            // above _wsQueueConstants() in StreamK.py). A per-queue-stride
            // reservation here would therefore have reserved bytes nothing ever
            // addresses, and would have made this launch-path threshold disagree
            // with the two workspace-size queries (requiredWorkspaceSize() and
            // computeStreamKDecisions()), which carry no such term.
            size_t idealWorkspace
                = customParallel ? customParallelWorkspace() : partialTileSize(sk.grid);
            // If given workspace is less than ideal, we can fall back to DP mode
            // Performance will likely be lower, but the kernel can run if workspace is unavailable.
            // (The non-power-of-two XCD case is handled earlier by explicit
            // rejection, not by a silent fall back to tree reduction.)
            if(idealWorkspace > problem.workspaceSize())
            {
                sk.reduction = origami::reduction_t::tree;
                sk.grid      = tiles;
            }
        }

        // A kernel without tree support runs every other outcome data parallel:
        // one workgroup per tile, no partials and no flags.
        if(customDataParallelClamp(sk.reduction))
        {
            sk.reduction = origami::reduction_t::none;
            sk.grid      = tiles;
            return sk;
        }

        if(handwrittenCustomKernel() && sk.reduction == origami::reduction_t::parallel)
            sk.workspaceBytes = customParallelWorkspace();
        else if(sizeMapping.requiresPartialReduction() && sk.grid > 0)
        {
            if(sk.reduction == origami::reduction_t::parallel && tiles > 0)
                sk.workspaceBytes = requiredWorkspaceSizeGsu(problem, hardware, sk.grid / tiles);
            else if(StreamK::straddlesTiles(itersPerTile, sk.grid, tiles) && !streamKDP
                    && !uniformOrderDP)
                sk.workspaceBytes = partialTileSize(sk.grid);
        }
        return sk;
    }

    namespace
    {
        // Thread-local tally of the uniform-summation-order selection filter.
        //
        // Capacity is fixed and the token strings are borrowed rather than
        // copied, so recording a rejection never allocates. The token set is
        // closed and small (one literal per clause of the launch-obstacle
        // helper), so a linear scan is cheaper than any keyed container and
        // keeps the report in a deterministic insertion order.
        constexpr size_t uniformSummationOrderTallyCapacity = 32;

        struct UniformSummationOrderTally
        {
            char const* tokens[uniformSummationOrderTallyCapacity] = {};
            size_t      counts[uniformSummationOrderTallyCapacity] = {};
            size_t      distinct                                   = 0;
            // Candidates that reached the uniform-summation-order filter, i.e.
            // that had already satisfied every other selection predicate.
            size_t examined = 0;
            size_t refused  = 0;
        };

        UniformSummationOrderTally& uniformSummationOrderTally()
        {
            static thread_local UniformSummationOrderTally tally;
            return tally;
        }

        void uniformSummationOrderTallyRecord(char const* token)
        {
            UniformSummationOrderTally& tally = uniformSummationOrderTally();
            ++tally.refused;

            // Every clause tags itself, so a null token means a clause was
            // added without one. Naming that case is better than dropping the
            // rejection out of the total.
            if(token == nullptr)
                token = "Untagged";

            for(size_t i = 0; i < tally.distinct; ++i)
            {
                if(std::strcmp(tally.tokens[i], token) == 0)
                {
                    ++tally.counts[i];
                    return;
                }
            }

            if(tally.distinct == uniformSummationOrderTallyCapacity)
            {
                // Unreachable while the token set is smaller than the capacity;
                // folding rather than dropping keeps the counts summing to
                // refused if a future clause pushes it over.
                ++tally.counts[uniformSummationOrderTallyCapacity - 1];
                return;
            }

            tally.tokens[tally.distinct] = token;
            tally.counts[tally.distinct] = 1;
            ++tally.distinct;
        }

        // HIPBLASLT_USO_BYPASS_REFUSALS: names each bypassed refusal once per kernel and clause.
        // token may be null (an untagged refusal).
        void reportBypassedUniformSummationOrderRefusal(std::string const& kernel,
                                                        char const*        token,
                                                        std::string_view   where)
        {
            const std::string_view tag = token != nullptr ? token : "Untagged";
            std::string            key;
            key.append(where).append(1, '|').append(tag).append(1, '|').append(kernel);

            static std::mutex            mutex;
            static std::set<std::string> reported;
            std::lock_guard<std::mutex>  lock(mutex);
            if(!reported.insert(std::move(key)).second)
                return;
            std::cerr << "hipBLASLt warning: HIPBLASLT_USO_BYPASS_REFUSALS bypassed the "
                         "uniform summation order "
                      << where << " refusal " << tag << " for kernel " << kernel
                      << " (the first refusal found; later checks were not evaluated)" << std::endl;
        }

        // Statically-knowable reasons a StreamK launch cannot be shown
        // row-uniform: no resolved grid, reduction strategy or Synchronizer
        // pointer is consulted, so the launch-obstacle helper (used by both
        // checkUniformSummationOrder() and uniformSummationOrderSupported())
        // can share one implementation and cannot disagree. Returns an empty
        // string when nothing here objects.
        //
        // Each rejection also names itself through obstacleToken (see the
        // declaration of uniformSummationOrderLaunchObstacle) so a diagnostic
        // never has to recover the reason by matching on the prose.
        //
        // Keep layout-specific scale alignment separate from the reduction
        // checks: a uniform K partition must also preserve the scale indices.
        std::string streamKUniformSummationOrderObstacle(
            ContractionSolution const&                solution,
            ContractionSolution::Problem const&       problem,
            char const**                              obstacleToken)
        {
            const auto& sizeMapping = solution.sizeMapping;
            const auto& problemType = solution.problemType;
            auto refuse = [&](char const* token, std::string detail) -> std::string {
                if(obstacleToken != nullptr)
                    *obstacleToken = token;
                return detail;
            };

            // Atomic fixup accumulates partial tiles in arrival order.
            if(sizeMapping.streamKAtomic != 0)
                return refuse("StreamKAtomic", "StreamKAtomic=1");

            // The partials write and the fixup read both build their store
            // state coordinate-agnostically (lane-linear addressing, no
            // coord0/coord1 term), which is what makes an out-of-range lane
            // unable to influence an in-range one. UseInitialStridesCD turns
            // optSingleColVgpr/optSharedColVgpr off outright
            // (AsmStoreState.py), giving every element its own address calc, so
            // that premise no longer holds. Note the parameter is mapOptional
            // in the solution serialization: a record omitting it reads false,
            // so this rejection is only as good as the logic files.
            if(problemType.useInitialStridesCD)
                return refuse("UseInitialStridesCD",
                              "UseInitialStridesCD=1 disables the coordinate-agnostic store "
                              "addressing the StreamK partials path relies on");

            // Same premise, different switch: more than one packed index in
            // dimension 0 selects per-column address VGPRs and more than one in
            // dimension 1 selects per-element ones (AsmStoreState.py). This is
            // the expression the file already uses for the same question in
            // projectedPerformance()/calculateDimensionM().
            if(problem.freeIndicesA().size() > 1 || (sizeMapping.packBatchDims & 0x1))
                return refuse("PackedC0Index",
                              "a packed C0 index set disables the coordinate-agnostic store "
                              "addressing the StreamK partials path relies on");
            if(problem.freeIndicesB().size() > 1 || (sizeMapping.packBatchDims & 0x2))
                return refuse("PackedC1Index",
                              "a packed C1 index set disables the coordinate-agnostic store "
                              "addressing the StreamK partials path relies on");

            // WaveSplitK and LocalSplitU are mutually exclusive projections of
            // WorkGroup[2] (Solution.py), so WorkGroup[2] > 1 with LocalSplitU
            // == 1 is exactly WaveSplitK. Its redundant-lane store mask covers
            // the D/TD stores, not the WS partials store StreamK uses, so all
            // NumWaveSplitK lanes would write the same workspace address. No
            // shipped solution combines the two; keeping the check inside the
            // StreamK scope is deliberate, since every shipped WaveSplitK
            // solution has StreamK=0 and refusing those would buy nothing.
            if(sizeMapping.workGroupSize.z > 1 && sizeMapping.LocalSplitU <= 1)
                return refuse("WaveSplitK",
                              "WaveSplitK (WorkGroup[2]="
                                  + std::to_string(sizeMapping.workGroupSize.z)
                                  + " with LocalSplitU=" + std::to_string(sizeMapping.LocalSplitU)
                                  + ") does not mask redundant lanes on the StreamK partials "
                                    "store");

            // MX block scaling. Detected from the problem type, never from a
            // kernel-name substring: thousands of shipped f32 records carry an
            // _MX_ token that comes from F32XdlMathOp=XFloat32 and have no
            // scale tensor at all, and MXBlock* is only ever emitted at
            // problem-type level in the logic files.
            // InMemorySwizzle's TDM path computes StreamK offsets from each
            // tensor's generated iteration increment.
            if((problemType.mxBlockA != 0 || problemType.mxBlockB != 0)
               && problemType.mxScaleFormat != 2) // InMemorySwizzle
            {
                // The granule size below is derived for one specific geometry.
                // Change the swizzle format, the block size or MatrixInstK and
                // 256 silently becomes the wrong number rather than a violated
                // one, so pin the envelope the derivation covers. All shipped
                // MX solutions satisfy all three.
                if(problemType.mxScaleFormat != 1)
                    return refuse("MXScaleFormat",
                                  "MX scale format " + std::to_string(problemType.mxScaleFormat)
                                      + " under StreamK is not audited for uniform summation "
                                        "order");
                if((problemType.mxBlockA != 0 && problemType.mxBlockA != 32)
                   || (problemType.mxBlockB != 0 && problemType.mxBlockB != 32))
                    return refuse("MXBlockSize",
                                  "an MX block size other than 32 under StreamK is not audited "
                                  "for uniform summation order");
                if(sizeMapping.matrixInstruction[2] != 128)
                    return refuse("MXMatrixInstK",
                                  "MX with MatrixInstK="
                                      + std::to_string(sizeMapping.matrixInstruction[2])
                                      + " under StreamK is not audited for uniform summation "
                                        "order");

                // The gfx950 HostPreSwizzle scale layout packs 32 M/N rows x 8
                // MX blocks into one 256-byte granule addressed lane-linearly,
                // so byte position inside a granule encodes both a row and a
                // K-block. StreamK shifts the scale SRD by a scalar
                // StreamKLocalStart*DepthU bytes; unless that is a whole number
                // of granules it permutes rows against K-blocks and different
                // rows of one tile consume scales from different K positions.
                // Solution validation already forces this for MX fp4 (duUnit =
                // numSubIterK * MatrixInstK * LocalSplitU = 256) but admits
                // DepthU=128 for MX fp8, so assert it here.
                //
                // What a cut has to land on is the K span StreamK treats as
                // indivisible, not DepthU. skKGranularity() is the number of
                // iterations in one scale epoch, and every host packer and
                // device mapping site cuts the flat space in whole epochs of
                // tiles padded to a whole epoch (StreamK::paddedItersPerTile), so the
                // cut quantum is DepthU * that unit whatever the tile's real K
                // is. The tile's iteration count does not enter into it.
                constexpr size_t mxScaleSwizzleGranuleK = 256; // lrSubtileShape[1](2) * instK(128)
                const size_t     skKCutQuantumK
                    = sizeMapping.depthU * solution.skKGranularity();
                if(skKCutQuantumK % mxScaleSwizzleGranuleK != 0)
                    return refuse("MXScaleSwizzleGranule",
                                  "StreamK K-cut quantum " + std::to_string(skKCutQuantumK)
                                      + " (DepthU=" + std::to_string(sizeMapping.depthU)
                                      + ") is not a multiple of the MX scale swizzle granule (256 "
                                        "K elements), so a StreamK K-cut can land inside a "
                                        "granule");
            }

            return {};
        }
    }

    bool ContractionSolution::uniformSummationOrderSupported(Problem const&  problem,
                                                             Hardware const& hardware) const
    {
        if(problem.getParams().uniformSummationOrder() == 0)
            return true;

        PersistentLaunchSettings launch;
        uint32_t        gsu        = 0;
        size_t          resolvedGA = 0;

        if(problem.groupedGemm())
        {
            // generateSingleCallGroupedGemm() packs skGrid == 0 and reads
            // sizeMapping.globalAccumulation directly. Matching that here is
            // what keeps a grouped StreamK winner from surviving selection and
            // then failing the launch gate on grid == 0.
            gsu        = problem.getParams().gsu() > 0 ? problem.getParams().gsu()
                                                       : calculateAutoGSU(problem, &hardware);
            resolvedGA = sizeMapping.globalAccumulation;
        }
        else
        {
            const uint32_t autoGsuVal = calculateAutoGSU(problem, &hardware);
            gsu = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsuVal;
            launch = sizeMapping.isPersistentDataParallel() ? resolvePersistentSettings(problem, hardware)
                                                   : resolveStreamKSettings(problem, hardware);
            resolvedGA = problem.getAccumulation(hardware, sizeMapping, gsu);
        }

        // The Synchronizer pointer is not allocated at heuristic time; skip
        // that one launch-only clause. Everything else the gate would refuse
        // is dropped here so findTopSolutions / isAlgoSupported return only
        // kernels this problem can launch under USO.
        //
        // The token is collected only to be tallied: a lookup that ends with no
        // admissible solution reports which clauses emptied it, which is the
        // only way to tell "uniform summation order refused everything" from
        // "nothing matched this problem in the first place". Tallying is off
        // unless TENSILE_DB bit 0x400000 is set and never changes the verdict.
        char const*       obstacleToken = nullptr;
        const std::string obstacle      = uniformSummationOrderLaunchObstacle(
            problem, hardware, launch, resolvedGA, gsu, nullptr, false, &obstacleToken);

        // A refusal HIPBLASLT_USO_BYPASS_REFUSALS bypasses is tallied as admitted.
        const bool bypassed
            = !obstacle.empty() && Debug::Instance().bypassUniformSummationOrderRefusals();
        if(Debug::Instance().printNoSolutionUniformSummationOrder())
        {
            ++uniformSummationOrderTally().examined;
            if(!obstacle.empty() && !bypassed)
                uniformSummationOrderTallyRecord(obstacleToken);
        }

        if(bypassed)
        {
            reportBypassedUniformSummationOrderRefusal(kernelName, obstacleToken, "selection");
            return true;
        }

        return obstacle.empty();
    }

    bool ContractionSolution::deviceScalarAlphaSupported(Problem const& problem) const
    {
        return !problem.getParams().deviceScalarAlpha()
               || scaleAlphaSupportsDeviceScalar(problemType.useScaleAlphaVec);
    }

    bool ContractionSolution::deviceScalarAlphaSupported(std::vector<Problem> const& problems) const
    {
        if(problems.empty())
            return false;
        const bool scalar = problems.front().getParams().deviceScalarAlpha();
        // internalArg0[11] is shared by the whole launch. Pointers remain per GEMM.
        for(auto const& problem : problems)
            if(problem.getParams().deviceScalarAlpha() != scalar
               || !deviceScalarAlphaSupported(problem))
                return false;
        return true;
    }

    void uniformSummationOrderSelectionTallyReset()
    {
        uniformSummationOrderTally() = UniformSummationOrderTally{};
    }

    std::string uniformSummationOrderSelectionTallyReport(size_t& examined, size_t& refused)
    {
        UniformSummationOrderTally const& tally = uniformSummationOrderTally();
        examined                                = tally.examined;
        refused                                 = tally.refused;

        if(tally.distinct == 0)
            return "none";

        // Most frequent first, insertion order breaking ties, so the same run
        // always renders the same string.
        std::vector<size_t> order(tally.distinct);
        for(size_t i = 0; i < tally.distinct; ++i)
            order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return tally.counts[a] > tally.counts[b];
        });

        std::string report;
        for(size_t i = 0; i < order.size(); ++i)
        {
            if(i != 0)
                report += ',';
            report += tally.tokens[order[i]];
            report += ':';
            report += std::to_string(tally.counts[order[i]]);
        }
        return report;
    }

    std::string ContractionSolution::uniformSummationOrderLaunchObstacle(
        Problem const&         problem,
        Hardware const&        hardware,
        PersistentLaunchSettings const& launch,
        size_t                 resolvedGlobalAccumulation,
        uint32_t               gsu,
        void const*            synchronizer,
        bool                   requireSynchronizer,
        char const**           obstacleToken) const
    {
        auto refuse = [&](char const* token, std::string detail) -> std::string {
            if(obstacleToken != nullptr)
                *obstacleToken = token;
            return detail;
        };

        // rocRoller Stream-K is not USO compliant when its grid splits output
        // tiles. A data-parallel rocRoller kernel declares uniformSummationOrder.
        if(usesRocRollerStreamK())
        {
            uint32_t grid = 0;
            try
            {
                grid = rocRollerStreamKGrid(problem, hardware);
            }
            catch(RocRollerStreamKBatchError const&)
            {
                return refuse("RocRollerStreamKBatch",
                              "rocRoller Stream-K launches a single batch");
            }
            catch(std::runtime_error const&)
            {
                return refuse("RocRollerStreamKGrid",
                              "rocRoller Stream-K grid is not available");
            }
            const bool uneven = problem.problemSizes().size() >= 3
                                && rocRollerStreamKSplitsTilesUnevenly(
                                    static_cast<int64_t>(problem.problemSizes()[0]),
                                    static_cast<int64_t>(problem.problemSizes()[1]),
                                    static_cast<uint32_t>(customKernel.macrotile.x),
                                    static_cast<uint32_t>(customKernel.macrotile.y),
                                    grid);
            if(uneven)
                return refuse("RocRollerStreamKSplit",
                              "rocRoller Stream-K splits output tiles unevenly");
        }
        else if(handwrittenCustomKernel() && !customKernel.uniformSummationOrder)
        {
            return refuse("CustomKernel",
                          "custom kernel " + customKernel.name
                              + " is not supported under uniform summation order");
        }

        if(sizeMapping.isStreamK())
        {
            // The statically-knowable obstacles (atomic fixup,
            // UseInitialStridesCD, packed C0/C1, WaveSplitK, MX scale granule).
            // That helper tags itself, so the token is already set when it
            // objects.
            const std::string obstacle = streamKUniformSummationOrderObstacle(
                *this, problem, obstacleToken);
            if(!obstacle.empty())
                return obstacle;

            // Load-bearing rather than defensive: the grouped-GEMM callers pass
            // a default-constructed StreamKSettings, so this is what stands
            // between them and a division by zero below.
            if(launch.grid == 0)
                return refuse("StreamKGridZero", "the resolved StreamK grid is 0");

            // StreamK=5 hybrid runs the static (SK3) packing unless its
            // sub-mode resolves to dynamic. generateSingleCall() decides this
            // from the same problem and hardware, so the gate and the packer
            // cannot disagree about which ABI is in play.
            const bool effectiveDynamic = (sizeMapping.hasHybridAssignment())
                                              ? streamK5EffectiveDynamic(problem, hardware)
                                              : false;
            const bool staticTwoTilePacking
                = (sizeMapping.hasStaticAssignment()) || (sizeMapping.hasHybridAssignment() && !effectiveDynamic);

            // Batch-inclusive tile count, matching the value the StreamK
            // resolution and the kernel-arg packing both use.
            const size_t tiles = usesStreamKSpatialCluster() ? launch.clusterSchedule.blocks
                                 : handwrittenCustomKernel() ? launch.totalTiles
                                                             : problem.getNumTiles(sizeMapping, 1);

            const bool dynamicQueue = sizeMapping.hasDynamicAssignment() || effectiveDynamic;
            // Tree reduction and the dynamic-queue parallel reduction both keep
            // the Flags the work queues and the arrival fixup use.
            if(requireSynchronizer
               && (launch.reduction == origami::reduction_t::tree
                   || (launch.reduction == origami::reduction_t::parallel && dynamicQueue))
               && sizeMapping.streamKAtomic == 0 && !sizeMapping.isPersistentDataParallel()
               && synchronizer == nullptr)
                return refuse("SynchronizerNull", "the StreamK Synchronizer/Flags pointer is null");

            if(launch.reduction == origami::reduction_t::parallel && dynamicQueue)
            {
                // Hybrid's dynamic parallel reduction splits every tile alike
                // and PostGSU sums the parts in part order, so it is row-uniform.
            }
            else if(launch.reduction == origami::reduction_t::parallel)
            {
                // Parallel packs AddressFlags == 0 and does not use the tree
                // static-split model. Admit only when the shared helper proves
                // the launch is row-uniform; otherwise fail closed.
                if(!StreamK::isParallelReductionRowUniform(launch.reduction,
                                                           launch.grid,
                                                           sizeMapping.streamKAtomic,
                                                           staticTwoTilePacking,
                                                           tiles))
                    return refuse(
                        "ParallelReductionNotRowUniform",
                        "the resolved StreamK parallel reduction is not row-uniform: tiles="
                            + std::to_string(tiles) + " grid=" + std::to_string(launch.grid)
                            + " streamKAtomic=" + std::to_string(sizeMapping.streamKAtomic)
                            + " staticTwoTilePacking=" + (staticTwoTilePacking ? "1" : "0"));
            }
            else if(launch.reduction == origami::reduction_t::tree)
            {
                if(staticTwoTilePacking)
                {
                    // Clamped exactly as generateSingleCall() clamps it, so K==0
                    // resolves the same way on both sides.
                    const size_t itersPerTile
                        = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));

                    AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
                    if(pAMDGPU == nullptr)
                        return refuse("HardwareNotAMDGPU",
                                      "the StreamK split cannot be recomputed for this hardware");

                    // The same helper generateSingleCall() packs from, so the gate
                    // reasons about the split the kernel actually performs.
                    const StreamK::Static::Split split
                        = usesStreamKSpatialCluster() ? launch.clusterSchedule.split
                          : StreamK::Static::computeSplit(
                              tiles,
                              itersPerTile,
                              launch.grid,
                              pAMDGPU != nullptr ? pAMDGPU->skFullTiles : 1,
                              sizeMapping.isPersistentDataParallel()
                                  || streamKUniformOrderDataParallel(
                                      problem, hardware, tiles, launch.grid, &effectiveDynamic),
                              skKGranularity());

                    // Capability AND the mode bit: the packer only sets
                    // MagicShiftItersPerTile bit 29 -- the bit the kernel
                    // branches on -- when both hold, so both have to be modelled
                    // here. The mode term is currently always true here (both
                    // callers of uniformSummationOrderLaunchObstacle() return
                    // early when the mode is off); it is passed explicitly so the
                    // helper keeps meaning "the mapping the device will perform"
                    // if this region is ever refactored.
                    const bool perTileActive = internalArgsSupport.perTileExtraIters
                                               && problem.getParams().uniformSummationOrder() != 0;
                    if(!StreamK::Static::isRowUniform(split,
                                                      tiles,
                                                      itersPerTile,
                                                      launch.grid,
                                                      internalArgsSupport.perTileExtraIters,
                                                      problem.getParams().uniformSummationOrder() != 0,
                                                      skKGranularity()))
                        return refuse(
                            "StaticSplitNotRowUniform",
                            "the StreamK split is not row-uniform: tiles=" + std::to_string(tiles)
                                + " itersPerTile=" + std::to_string(itersPerTile)
                                + " grid=" + std::to_string(launch.grid)
                                + " skTiles=" + std::to_string(split.args.skTiles)
                                + " skItersPerWG=" + std::to_string(split.args.itersPerWG)
                                + " extraIters=" + std::to_string(split.extraIters)
                                + " perTileExtraIters=" + (perTileActive ? "1" : "0"));
                }

                // The dynamic-queue variants are row-uniform while every output
                // tile stays whole (SKTiles 0) or every tile splits alike.
                if(dynamicQueue)
                {
                    const StreamK::Dynamic::KernelArguments dyn
                        = launchDynamicSplit(*this, launch, problem, hardware);
                    if(!StreamK::Dynamic::isRowUniform(dyn, tiles))
                        return refuse("DynamicQueueSKTiles",
                                      "the dynamic-queue StreamK path is packing SKTiles="
                                          + std::to_string(dyn.tiles) + " of "
                                          + std::to_string(tiles) + " tiles");
                }
            }
            // The data-parallel clamp, one workgroup per tile, splits no tile.
            else if(!(launch.reduction == origami::reduction_t::none && launch.grid == tiles
                      && customDataParallelClamp(launch.reduction)))
            {
                return refuse("UnknownReduction",
                              "the resolved StreamK reduction is neither tree nor parallel");
            }
        }

        // The resolved value, which can differ from sizeMapping.globalAccumulation
        // when AdaptiveGemmGSUA is enabled, is the one the kernel sees. 2
        // (MultipleBuffer), 3 (MultipleBufferSingleKernel) and 4 (PartialsBuffer)
        // are always row-uniform; 0 (none) and 1 (SingleBuffer) only accumulate
        // atomically once the effective GSU splits K, and are a plain write to D
        // at GSU 1.
        const bool accumulationRowUniform
            = resolvedGlobalAccumulation == 2 || resolvedGlobalAccumulation == 3
              || resolvedGlobalAccumulation == 4
              || ((resolvedGlobalAccumulation == 0 || resolvedGlobalAccumulation == 1) && gsu <= 1);
        if(!accumulationRowUniform)
            return refuse("GlobalAccumulation",
                          "resolved GlobalAccumulation="
                              + std::to_string(resolvedGlobalAccumulation)
                              + " with GSU=" + std::to_string(gsu) + " is not row-uniform");

        // Recomputes exactly what generateSingleCall() packs. The clamp in
        // calculateAutoStaggerU() forces StaggerU off under uniform summation
        // order. Check the resolved result too.
        const int32_t autoWGM = std::get<0>(calculateAutoWGM(problem, &hardware, launch.grid));
        const auto   resolvedStaggerUParams
            = calculateAutoStaggerU(problem, &hardware, launch.grid, autoWGM);
        const size_t resolvedStaggerUMapping = std::get<0>(resolvedStaggerUParams);
        const size_t resolvedStaggerU        = std::get<1>(resolvedStaggerUParams);
        if(resolvedStaggerU != 0)
            return refuse("ResolvedStaggerU",
                          "the resolved StaggerU is " + std::to_string(resolvedStaggerU)
                              + " with mapping " + std::to_string(resolvedStaggerUMapping));

        // Only a handwritten custom kernel can carry a stagger the host cannot
        // reach. A generated kernel takes StaggerU exclusively from the packed
        // internal argument: the solution's StaggerU survives code generation
        // only as an SGPR-pool sizing input, so two solutions differing only in
        // StaggerU -- or only in SupportCustomStaggerU -- emit byte-identical
        // assembly, and every generated wrap site unpacks the runtime value.
        // The clamp above therefore does reach it, and !internalArgsSupport
        // .staggerU says nothing about whether the kernel staggers; it only
        // says the host declines to write the field, which leaves it 0.
        //
        // A handwritten custom kernel is one with a non-empty customKernel.name
        // that the generator did not produce (customKernel.generated == false);
        // see handwrittenCustomKernel(). Those are frozen assembly and may bake
        // a literal stagger into the loop, which no host-side clamp can undo.
        //
        // The CustomKernel clause at the top of this function admits only the
        // handwritten kernels that declare customKernel.uniformSummationOrder;
        // this still refuses one of those whose stagger is compiled in.
        if(handwrittenCustomKernel() && sizeMapping.staggerU != 0)
            return refuse("CompiledInStaggerU",
                          "this kernel has a compiled-in StaggerU="
                              + std::to_string(sizeMapping.staggerU)
                              + " that the host cannot clamp");

        return {};
    }

    void ContractionSolution::checkUniformSummationOrder(Problem const&         problem,
                                                         Hardware const&        hardware,
                                                         PersistentLaunchSettings const& launch,
                                                         size_t      resolvedGlobalAccumulation,
                                                         uint32_t    gsu,
                                                         void const* synchronizer) const
    {
        if(problem.getParams().uniformSummationOrder() == 0)
            return;

        char const*       obstacleToken = nullptr;
        const std::string reason        = uniformSummationOrderLaunchObstacle(problem,
                                                                       hardware,
                                                                       launch,
                                                                       resolvedGlobalAccumulation,
                                                                       gsu,
                                                                       synchronizer,
                                                                       true,
                                                                       &obstacleToken);
        if(!reason.empty() && Debug::Instance().bypassUniformSummationOrderRefusals())
        {
            reportBypassedUniformSummationOrderRefusal(kernelName, obstacleToken, "launch");
            return;
        }
        if(!reason.empty())
        {
            throw UniformSummationOrderError(
                "hipBLASLt Error: solution '" + this->kernelName
                + "' cannot guarantee uniform summation order for this launch: " + reason);
        }
    }

    namespace
    {
        // The grid static StreamK selects for reductionStrat: a fixed grid, the
        // persistentDynamicGrid algorithm (origami select_grid_size, whose own
        // workspace check returns tiles), or the CU-count settings. Static
        // StreamK adjusts it further per launch (getPersistentGridImpl(),
        // resolveStreamKSettings()); the dynamic split derives its parts from it
        // (ContractionSolution::streamKDynamicDecomposition()).
        size_t selectStaticGrid(ContractionSolution const&    self,
                                ContractionProblemGemm const& problem,
                                Hardware const&               hardware,
                                origami::reduction_t          reductionStrat,
                                bool*                         outFixedGridUsed)
        {
            AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);

            assert(pAMDGPU != nullptr && pAMDGPU->computeUnitCount != 0);
            size_t cuCount = pAMDGPU->computeUnitCount;

            // User-specified grid size for persistent execution.
            if(pAMDGPU->persistentFixedGrid > 0)
            {
                if(outFixedGridUsed)
                    *outFixedGridUsed = true;
                return pAMDGPU->persistentFixedGrid;
            }
            else if(pAMDGPU->persistentDynamicGrid > 0)
            {
                size_t z = 1;
                for(size_t i = 0; i < problem.boundIndices().size(); ++i)
                {
                    z *= problem.boundSize(i);
                }
                size_t x     = 1;
                size_t y     = 1;
                size_t batch = 1;
                for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
                {
                    x *= problem.freeSizeA(i);
                }
                for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
                {
                    y *= problem.freeSizeB(i);
                }
                for(size_t i = 0; i < problem.batchIndices().size(); ++i)
                {
                    batch *= problem.batchSize(i);
                }
                hip::HipAMDGPU const* hipAMDGPU
                    = dynamic_cast<hip::HipAMDGPU const*>(&hardware);

                // Fold both CU budgets into origami_problem.num_cus (the single
                // source of truth select_grid_size derives its budget from).
                // smCountTarget and persistentMaxCUs each use 0 to mean "no cap"; take the
                // tighter (minimum) positive cap so the analytical path honors both.
                auto   smt       = problem.getParams().smCountTarget(); // int, 0 = no cap
                auto   maxCUs       = pAMDGPU->persistentMaxCUs;                   // int, 0 = no cap
                size_t budget    = 0;                                  // 0 = use all CUs
                if(smt > 0)
                    budget = static_cast<size_t>(smt);
                if(maxCUs > 0)
                    budget = (budget == 0) ? static_cast<size_t>(maxCUs)
                                           : std::min(budget, static_cast<size_t>(maxCUs));

                origami::problem_t origami_problem = {
                    .size        = {x, y, z},
                    .batch       = batch,
                    // CU budget hint; 0 = use all CUs.
                    .num_cus     = budget,
                    .a_transpose = problem.transA() ? origami::transpose_t::T
                                                    : origami::transpose_t::N,
                    .b_transpose = problem.transB() ? origami::transpose_t::T
                                                    : origami::transpose_t::N,
                    .a_dtype     = datatypeToAnalyticalDatatype(problem.a().dataType()),
                    .b_dtype     = datatypeToAnalyticalDatatype(problem.b().dataType()),
                    .mi_dtype    = datatypeToAnalyticalDatatype(problem.computeInputTypeA()),
                };
                setOrigamiMXBlockSizes(origami_problem, problem);
                if(Debug::Instance().printPropertyEvaluation() && self.sizeMapping.CUOccupancy <= 0)
                {
                    std::cerr << "TensileLite::DEBUG: sizeMapping.CUOccupancy="
                              << self.sizeMapping.CUOccupancy
                              << " (<=0) for kernel '" << self.kernelName
                              << "'; clamping to 1 for origami grid selection.\n";
                }
                // The config Origami ranked this kernel with, and the launch's own workspace
                // and reduction.
                origami::config_t origami_config = makeOrigamiConfig(self);
                // The spatial-cluster schedule re-cuts this grid and checks its own
                // (unpadded) workspace requirement, so the per-WG tile check must not
                // turn the exact size it reports into a whole-tile grid.
                origami_config.workspace_size = self.usesStreamKSpatialCluster()
                                                    ? std::numeric_limits<size_t>::max()
                                                    : problem.workspaceSize();
                origami_config.workspace_size_per_elem_c
                    = self.sizeMapping.isPersistentDataParallel()
                          ? static_cast<size_t>(
                                DataTypeInfo::Get(self.problemType.computeType).elementSize)
                          : self.sizeMapping.workspaceSizePerElemC;
                // The existing grid predictor was calibrated with this model
                // for whole-tile launches. This adapter preserves its grid policy;
                // the DataParallel launch itself has no reduction strategy.
                origami_config.reduction_strategy = self.sizeMapping.isPersistentDataParallel()
                                                        ? origami::reduction_t::tree
                                                        : reductionStrat;
                origami_config.tree_split_needs_divisor = self.customTreeSplitNeedsDivisor();

                TENSILE_ASSERT_EXC(hipAMDGPU->analyticalHardware != nullptr);

                return origami::streamk::select_grid_size(
                    origami_problem,
                    *(hipAMDGPU->analyticalHardware),
                    origami_config,
                    static_cast<origami::grid_selection_t>(pAMDGPU->persistentDynamicGrid));
            }
            // Limit the CUs persistent execution uses to the hardware or specified maximum,
            // whichever is minimum.
            else if(pAMDGPU->persistentMaxCUs > 0)
            {
                return std::min(cuCount, static_cast<size_t>(pAMDGPU->persistentMaxCUs));
            }

            // Multiply the cuCount with a constant factor (c), and launch
            // c * cuCount number of persistent workgroups.
            else if(pAMDGPU->persistentGridMultiplier > 1)
            {
                return cuCount * pAMDGPU->persistentGridMultiplier;
            }

            // If no option is specified, launch exactly cuCount worth of workgroups.
            return cuCount;
        }

        size_t getPersistentGridImpl(ContractionSolution const& self,
                             ContractionProblemGemm const& problem,
                             Hardware const&               hardware,
                             size_t                        tiles,
                             origami::reduction_t          reductionStrat,
                             bool const*                   sk5EffectiveDynamic,
                             bool*                         outFixedGridUsed,
                             bool*                         outTreeBoundsFallback,
                             bool*                         outClusterDPGridClamp,
                             size_t*                       outSelectedGrid,
                             StreamK::Dynamic::KernelArguments const* dynamicSplit)
        {
            if(outFixedGridUsed)
                *outFixedGridUsed = false;
            if(outTreeBoundsFallback)
                *outTreeBoundsFallback = false;
            if(outClusterDPGridClamp)
                *outClusterDPGridClamp = false;

            // Both the grid choice below and the flag-region clamp at the end
            // need the resolved StreamK 5 sub-mode, and resolving it is not
            // free: streamK5EffectiveDynamic() can throw (TENSILE_ASSERT_EXC on
            // a missing analytical hardware) and prints a debug line, so a
            // second call would double-print and widen the throw surface.
            // Resolve it at most once, and only when a caller that did not
            // already hand one down actually asks. Returns false for a
            // non-Hybrid assignment, where there is no per-launch sub-mode.
            bool sk5DynamicKnown = false;
            bool sk5DynamicValue = false;
            auto sk5DynamicSubMode = [&]() -> bool {
                if(!self.sizeMapping.hasHybridAssignment())
                    return false;
                if(!sk5DynamicKnown)
                {
                    sk5DynamicValue  = (sk5EffectiveDynamic != nullptr)
                                           ? *sk5EffectiveDynamic
                                           : self.streamK5EffectiveDynamic(problem, hardware);
                    sk5DynamicKnown = true;
                }
                return sk5DynamicValue;
            };

            // The dynamic decomposition, from the caller when it has one, else
            // computed at most once.
            std::optional<StreamK::Dynamic::KernelArguments> dynamicSplitValue;
            auto dynamicDecomposition = [&]() -> StreamK::Dynamic::KernelArguments const& {
                if(dynamicSplit != nullptr)
                    return *dynamicSplit;
                if(!dynamicSplitValue)
                    dynamicSplitValue = self.streamKDynamicDecomposition(problem, hardware, tiles);
                return *dynamicSplitValue;
            };

            AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);

            assert(pAMDGPU != nullptr && pAMDGPU->computeUnitCount != 0);
            size_t cuCount = pAMDGPU->computeUnitCount;

            size_t grid = 0;
            // A dynamic launch that keeps every tile whole: it uses no per-part
            // flags or arrival counters, so the flag-region clamp below skips it.
            // Only the dynamic grid policy sets it: fixed and CU-count grids keep
            // the clamp.
            bool dynamicWholeTiles = false;
            if(pAMDGPU->persistentFixedGrid == 0 && pAMDGPU->persistentDynamicGrid > 0
               && (self.sizeMapping.hasDynamicAssignment() || sk5DynamicSubMode()))
            {
                // Fill every CU to the kernel's occupancy, capped by the work
                // items and, when tiles are split, the flag region
                // (StreamK::Dynamic::computeSplit).
                grid              = dynamicDecomposition().grid;
                dynamicWholeTiles = dynamicDecomposition().tiles == 0;
            }
            else
            {
                grid = selectStaticGrid(self, problem, hardware, reductionStrat, outFixedGridUsed);
            }

            if(self.usesStreamKSpatialCluster())
            {
                if(outSelectedGrid) *outSelectedGrid = grid;
                return grid;
            }

            if(self.sizeMapping.isPersistentDataParallel())
            {
                if(outSelectedGrid) *outSelectedGrid = grid;
                if(self.sizeMapping.clusterDim.x > 1 || self.sizeMapping.clusterDim.y > 1)
                {
                    const auto geometry = spatialClusterGeometry(self, problem);
                    const size_t blocks = geometry.totalBlocks;
                    // The kernel includes padded peers in its 32-bit scheduling bound.
                    if(blocks > std::numeric_limits<uint32_t>::max() / geometry.clusterSize)
                        throw std::runtime_error(
                            "DataParallel cluster padded tile count exceeds the 32-bit scheduling limit");
                    size_t clusters = std::max(grid / geometry.clusterSize, size_t{1});
                    // PAP releases the next tile's LDS bank across the cluster
                    // before prefetching, so it uses the same persistent grid.
                    grid = checkedMultiply(std::max(std::min(clusters, blocks), size_t{1}),
                                           geometry.clusterSize);
                }
                else
                {
                    // hipExtModuleLaunchKernel takes uint32 work-item counts.
                    // Whole-tile scheduling still needs this launch bound even
                    // though it does not use StreamK's tree-fixup arithmetic.
                    const size_t maxGrid = std::numeric_limits<uint32_t>::max()
                                           / std::max(self.threadsPerWorkGroup(), size_t{1});
                    if(grid > maxGrid)
                    {
                        const size_t occupancy = std::max(self.sizeMapping.CUOccupancy, 1);
                        grid = std::min(cuCount * occupancy, maxGrid);
                    }
                }
                return grid;
            }

            // Generated static StreamK uses a 1-D worker grid. Choose complete
            // clusters before partitioning K or sizing workspace. Other cluster
            // layouts and handwritten kernels retain their own launch contracts.
            const size_t clusterWidth
                = self.sizeMapping.isStreamK() && self.sizeMapping.hasStaticAssignment()
                          && self.sizeMapping.clusterDim.y == 1
                          && self.sizeMapping.clusterDim.x > 1
                          && (self.customKernel.name.empty() || self.customKernel.generated)
                      ? self.sizeMapping.clusterDim.x : 1;
            auto alignWorkerGrid = [clusterWidth, &self](size_t workers) {
                if(clusterWidth > 1 && workers < clusterWidth)
                    throw std::invalid_argument(concatenate(
                        "StreamK worker budget ", workers, " is smaller than ClusterDim=[",
                        clusterWidth, ",1]; at least ", clusterWidth,
                        " workers are required (kernel '", self.kernelName, "')."));
                return clusterWidth > 1 ? (workers / clusterWidth) * clusterWidth : workers;
            };
            const size_t requestedGrid = grid;
            // Reject an undersized budget before either reduction path can
            // replace it with a whole-tile fallback or size partial workspace.
            grid = alignWorkerGrid(grid);
            if(clusterWidth > 1 && tiles > 0 && reductionStrat == origami::reduction_t::parallel)
            {
                // Parallel reduction also needs an integral number of workers
                // per tile. If no split fits, grid == tiles reconciles to tree
                // reduction and the whole-tile launch is padded above.
                const size_t splitMultiple = clusterWidth / std::gcd(tiles, clusterWidth);
                const size_t splits = (grid / tiles / splitMultiple) * splitMultiple;
                grid = tiles * std::max(splits, size_t{1});
            }
            if(clusterWidth > 1 && grid < requestedGrid && grid % clusterWidth == 0)
                StreamK::warnClusterGridAdjustment(self.kernelName, requestedGrid, grid, clusterWidth);

            // Under uniform-summation-order + static two-tile packing, snap the chain output
            // g0 onto an admissible uniform grid. F-star is never-upward
            // (g0 > tiles). When g0 < tiles, keep g0 and run all data-parallel
            // (skTiles = 0, see streamKUniformOrderDataParallel) so workgroups
            // still loop over several whole tiles. The mixed two-tile DP+SK split
            // is not an option there: ragged grids are not row-uniform, and
            // GridDividesTiles (tiles % g0 == 0) is a split gfx950 does not store
            // (workspace skipped, SK D rows stay poison). Kernels that cannot
            // take that path snap up to tiles (all-full) as before. Must
            // run before the magic-division guard below so that guard still
            // validates the final grid (a snap after it can emit out-of-range
            // itersPerWG). Same ABI predicate as checkUniformSummationOrder.
            if(problem.getParams().uniformSummationOrder() != 0 && tiles > 0 && grid > 0)
            {
                const bool effectiveDynamic
                    = (self.sizeMapping.hasHybridAssignment())
                      && (sk5EffectiveDynamic != nullptr
                              ? *sk5EffectiveDynamic
                              : self.streamK5EffectiveDynamic(problem, hardware));
                const bool staticTwoTilePacking
                    = (self.sizeMapping.hasStaticAssignment())
                      || (self.sizeMapping.hasHybridAssignment() && !effectiveDynamic);
                if(staticTwoTilePacking)
                {
                    const size_t g0 = grid;
                    // Same clamp as the packer / gate: K==0 yields I==0 otherwise.
                    const size_t I
                        = std::max(size_t{1}, problem.getItersPerTile(self.sizeMapping));
                    // "will RUN", not "is supported": the device branches on the
                    // packed uniform-summation-order bit, which the packer sets
                    // only when both terms hold. The mode term is redundant under
                    // the enclosing uniformSummationOrder() test but keeps the
                    // local meaning what the search below assumes.
                    const bool perTileExtraIters = self.internalArgsSupport.perTileExtraIters
                                                   && problem.getParams().uniformSummationOrder() != 0;

                    // The flag-region bound is a constraint ON this selection, not
                    // a correction applied after it. Every grid this snap can emit
                    // for F >= 2 is tiles * F > tiles, so tiles % grid == tiles
                    // != 0 and the flag clamp below would fire on exactly these
                    // grids -- rewriting tiles * F to StreamKFlagElements, which is
                    // not in general a multiple of tiles and so is refused by
                    // checkUniformSummationOrder as a non-row-uniform static split.
                    // Folding the bound in here instead means the search picks a
                    // uniform grid that already satisfies it and the clamp becomes
                    // a no-op, so the flag-region invariant is enforced exactly as
                    // before and never has to rewrite a uniform grid.
                    //
                    // Conditioned on the same three predicates the clamp uses, so a
                    // launch that never touches the flag region is not constrained
                    // by its size. The clamp's fourth predicate (tiles % grid !=
                    // 0) is implied for every F >= 2 candidate and so is omitted.
                    // The all-full grid (F == 1, grid == tiles) satisfies
                    // tiles % grid == 0, uses no flag region at all, and is
                    // therefore admissible at any tile count -- which is what keeps
                    // FStar = 1 a valid floor even when tiles itself exceeds the
                    // bound.
                    const bool flagRegionBinds
                        = self.sizeMapping.streamKAtomic == 0
                          && !self.sizeMapping.isPersistentDataParallel()
                          && reductionStrat != origami::reduction_t::parallel;

                    static_assert(StreamKFlagElements == origami::streamk::FLAG_ELEMENTS);
                    if(g0 < tiles)
                    {
                        // A grid below the tile count is kept when every tile runs whole.
                        if(!self.streamKUniformOrderDataParallel(
                               problem, hardware, tiles, g0, &effectiveDynamic))
                            grid = tiles;
                    }
                    else
                    {
                        grid = origami::streamk::uniform_grid(
                            g0,
                            tiles,
                            I,
                            reductionStrat,
                            clusterWidth,
                            perTileExtraIters,
                            self.partialTileSize(1),
                            problem.workspaceSize(),
                            flagRegionBinds ? static_cast<size_t>(StreamKFlagElements) : 0);
                    }

                    if(grid != g0
                       && (pAMDGPU->persistentFixedGrid > 0 || pAMDGPU->persistentMaxCUs > 0
                           || pAMDGPU->persistentGridMultiplier > 1))
                    {
                        StreamK::warnUniformityGridSnapOnce(g0, grid);
                    }
                }
            }

            // Give every non-empty work queue a home workgroup (see
            // StreamK::Dynamic::assertGridCoversQueues); part of grid selection, so
            // before outSelectedGrid.
            if(grid > 0 && StreamK::Dynamic::usesQueue(self.sizeMapping, sk5DynamicSubMode()))
            {
                const size_t totalItems = dynamicDecomposition().totalItems;
                const size_t minGrid = std::min(totalItems, StreamK::Dynamic::bakedQueueCount(hardware));
                if(grid < minGrid)
                {
                    if(Debug::Instance().printPropertyEvaluation())
                    {
                        std::cerr << "TensileLite::DEBUG: kernel '" << self.kernelName
                                  << "' dynamic StreamK grid " << grid << " leaves work queues "
                                  << "without a home workgroup; raising it to " << minGrid
                                  << ".\n";
                    }
                    if(pAMDGPU->persistentFixedGrid > 0 || pAMDGPU->persistentMaxCUs > 0)
                        StreamK::Dynamic::warnGridRaiseOnce(grid, minGrid);
                    grid = minGrid;
                }
            }

            // Grid selected by the config/CU/override logic, captured before the
            // "reset to tiles" tree-fixup-bounds fallback below.
            //
            // Captured AFTER the uniform-summation-order snap above, because that
            // snap is grid SELECTION under uniform summation order -- it is how an
            // admissible uniform grid is chosen -- and not one of the post-selection
            // fallbacks the launch summary attributes with `changedBy`. Capturing
            // ahead of it would report selected != final with changedBy = none,
            // which is exactly the unattributed-rewrite misreport the out-params
            // exist to prevent. The snap emits its own
            // StreamK::warnUniformityGridSnapOnce() note when it overrides an
            // explicitly requested grid, so the override is still observable.
            if(outSelectedGrid)
                *outSelectedGrid = grid;

            // Tree-fixup uses scalarUInt24DivideAndRemainder (dividend < 2^24, divisor < 2^16).
            // If we exceed those bounds, fall back to DP. The dynamic split
            // checks the same bounds and keeps every tile whole past them.
            if(reductionStrat == origami::reduction_t::tree)
            {
                const size_t itersPerTile = problem.getItersPerTile(self.sizeMapping);
                // numWorkItems = grid * threadsPerWorkGroup
                const size_t threadsPerWorkGroup = self.threadsPerWorkGroup();
                const size_t maxTiles = StreamK::treeFixupMaxTiles(threadsPerWorkGroup);

                if(StreamK::exceedsTreeFixupBounds(tiles, itersPerTile, grid, threadsPerWorkGroup))
                {
                    const size_t occupancy
                    = std::max(self.sizeMapping.CUOccupancy, static_cast<int>(1));
                    grid = (tiles >= maxTiles) ? alignWorkerGrid(cuCount * occupancy) : tiles;
                    if(outTreeBoundsFallback)
                        *outTreeBoundsFallback = true;
                }
            }

            // The flag region holds one int per Stream-K workgroup. The static
            // paths index it by CTA id ("flag offset based on CTA index" in
            // StreamK.py); SK4 and the SK4 sub-path of SK5 index it by partial
            // index instead ("flag offset based on partial index", StreamK.py
            // ~1742 and ~4033) off a base that already skips the work-queue
            // counters. Either way a grid wider than what that indexing reaches
            // would have workgroups writing past the end of their own block.
            // Every caller reaches grid through here and this is the last
            // write, so it is the one place the bound has to hold.
            //
            // Only the launches that actually reach the flags are bounded:
            //
            //   - atomic and ForceDPOnly kernels never take the pointer at all
            //     (see the Flags kernarg in singleCallArgs)
            //   - parallel reduction is passed Flags == nullptr, and the kernel
            //     branches on that to skip the flag protocol
            //   - a dynamic launch that keeps every tile whole (SKTiles == 0)
            //     publishes no partials, so it reads only the queue counters
            //   - tiles % grid == 0 spreads the tiles evenly over the
            //     workgroups, so no partial tiles exist to fix up. It is what
            //     excludes every data-parallel path: they all arrive at grid ==
            //     tiles, whether from K == 0, from the tree-fixup bound above,
            //     or from the data-parallel debug knob. The workspace sizing
            //     additionally skips itersPerTile == 1 (StreamK::straddlesTiles),
            //     which this clamp does not: clamping a grid whose flags are
            //     never written is only conservative, and widening the grid
            //     here would be a grid decision, not an allocation one.
            //   - a uniform-summation-order all-data-parallel launch packs
            //     skTiles = 0 (streamKUniformOrderDataParallel), so every tile
            //     is whole and no flag is ever written; clamping it would only
            //     throw away workgroups it chose to keep
            //
            // Clamping outside those cases would shrink a grid that has no flag
            // region to overrun, and against the data-parallel fallbacks it
            // would do real harm: the tree-fixup bound sets grid = tiles
            // precisely to leave Stream-K behind, and cutting that back would
            // return the launch to the K-split it was escaping. grid defaults
            // to the CU count, well inside the bound on a 256-CU gfx950, but
            // TENSILE_STREAMK_GRID_MULTIPLIER scales it with no cap of its own.
            //
            // Resolves the hybrid WorkAssignment's arm only for a launch that could be
            // all data-parallel under uniform summation order.
            auto uniformOrderDataParallel = [&]() -> bool {
                if(!StreamK::Static::uniformOrderDataParallel(
                       problem.getParams().uniformSummationOrder() != 0, tiles, grid))
                    return false;
                const bool effectiveDynamic = sk5DynamicSubMode();
                return self.streamKUniformOrderDataParallel(
                    problem, hardware, tiles, grid, &effectiveDynamic);
            };
            const bool usesFlagRegion = self.sizeMapping.streamKAtomic == 0
                                        && !self.sizeMapping.isPersistentDataParallel()
                                        && reductionStrat != origami::reduction_t::parallel
                                        && !dynamicWholeTiles && grid > 0 && (tiles % grid) != 0
                                        && !uniformOrderDataParallel();

            // SK4 and the SK4 sub-path of SK5 start their flags after the
            // per-XCD work-queue counters, so they index fewer entries than the
            // region holds. The rest index from 0 and keep all of them;
            // tightening every path would cost them grid they are entitled to.
            // On these paths StreamK::Dynamic::computeSplit() keeps skTiles * skSplit,
            // and the grid of a launch that splits tiles, within it; the clamp is
            // a backstop.
            size_t flagEntries = StreamKFlagElements;
            // The && short-circuits, so a launch that never reaches the flags
            // does not pay for resolving the SK5 sub-mode.
            if(usesFlagRegion && StreamK::Dynamic::usesQueue(self.sizeMapping, sk5DynamicSubMode()))
            {
                const size_t prefixEntries = StreamK::Dynamic::queueRegionBytes(hardware) / sizeof(int);
                // Subtracting is only safe while the prefix leaves entries
                // behind. Neither way in is reachable today: an unknown arch
                // reports a 0-byte prefix and is rejected before this by
                // StreamK::Dynamic::queueUnsupported, and no shipping part has a
                // cache line * XCD product anywhere near StreamKFlagElements
                // ints. Should one ever get here the full bound is kept, which
                // is the unsafe direction -- it would hand back grid past the
                // flags the kernel indexes -- so this guard is a placeholder
                // for a real decision, not a safe fallback.
                if(prefixEntries < flagEntries)
                    flagEntries -= prefixEntries;
            }

            if(usesFlagRegion && grid > flagEntries)
            {
                if(Debug::Instance().printPropertyEvaluation())
                {
                    std::cerr << "TensileLite::DEBUG: kernel '" << self.kernelName
                              << "' StreamK grid " << grid << " exceeds the " << flagEntries
                              << " usable entries of the " << StreamKFlagElements
                              << "-entry flag region (tiles=" << tiles
                              << "); clamping the grid to " << flagEntries << ".\n";
                }
                grid = alignWorkerGrid(flagEntries);
            }

            return grid;
        }
    } // namespace

    size_t ContractionSolution::getSKGrid(Problem const&       problem,
                                          Hardware const&      hardware,
                                          size_t               tiles,
                                          origami::reduction_t reductionStrat) const
    {
        if(usesStreamKSpatialCluster())
            return resolveClusteredStreamKSettings(problem, hardware).grid;
        return getPersistentGridImpl(*this, problem, hardware, tiles, reductionStrat, nullptr);
    }

    size_t ContractionSolution::threadsPerWorkGroup() const
    {
        return sizeMapping.workGroupSize.x * sizeMapping.workGroupSize.y
               * sizeMapping.workGroupSize.z;
    }

    size_t ContractionSolution::partialTileSize(size_t skGrid) const
    {
        // Partials tile per WG.
        // TODO batches
        // TODO round up for alignment?
        return origami::streamk::partial_tile_bytes(sizeMapping.macroTile.x,
                                                    sizeMapping.macroTile.y,
                                                    sizeMapping.workspaceSizePerElemC,
                                                    skGrid);
    }

    StreamK::Dynamic::KernelArguments ContractionSolution::streamKDynamicDecomposition(
        Problem const& problem, Hardware const& hardware, size_t tiles) const
    {
        StreamK::Dynamic::SplitInputs in;
        in.totalTiles   = tiles;
        in.itersPerTile = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));
        in.kGranularity = skKGranularity();
        // Handwritten kernels size their workspace from their own metadata, which
        // holds no split partials, so they keep every tile whole, overrides included.
        const bool    handwritten = handwrittenCustomKernel();
        AMDGPU const* pAMDGPU     = dynamic_cast<AMDGPU const*>(&hardware);
        if(pAMDGPU != nullptr)
        {
            in.residentGrid = StreamK::Dynamic::residentGrid(*pAMDGPU, sizeMapping.CUOccupancy);
            if(!handwritten)
            {
                in.overrideTiles = pAMDGPU->skTiles;
                in.overrideSplit = pAMDGPU->skSplit;
            }
        }
        // Split only on a dynamic path, where this decomposition runs, and never
        // for atomic kernels, which have no dynamic fixup to sum the parts with;
        // grouped GEMM keeps every tile whole. The arrival fixup also needs
        // kernel support (see InternalArgsSupport::arrivalFixup); parallel
        // reduction has its own conditions below.
        in.uniformSummationOrder = problem.getParams().uniformSummationOrder() != 0;
        const bool dynamicPath
            = sizeMapping.hasDynamicAssignment() || sizeMapping.hasHybridAssignment();
        // Atomic partials add in arrival order; the fixup and PostGSU add parts
        // in part order, which keeps uniform summation order.
        const bool splittable = sizeMapping.streamKAtomic == 0 && !handwritten && dynamicPath
                                && !problem.groupedGemm()
                                && !Debug::Instance().useStreamKDataParrallel();
        in.allowSplit = internalArgsSupport.arrivalFixup && splittable;
        // Parallel reduction (Hybrid only) stores through the static parallel
        // reduction's D-is-workspace arguments (strided batches only); its
        // bias-gradient store assumes one tile per workgroup.
        const bool parallelStoresSupported
            = problemType.stridedBatched
              && problem.batchMode() == ContractionProblemGemm::BATCHMODE::STRIDED
              && !(problemType.useGradient && problemType.useBias);
        in.allowParallel = internalArgsSupport.dynamicParallel && splittable
                           && sizeMapping.hasHybridAssignment() && parallelStoresSupported;
        in.unevenParts = internalArgsSupport.dynamicUnevenParts;
        // Arrival counters (and per-part flags) start after the queue counters.
        const size_t prefixEntries = StreamK::Dynamic::queueRegionBytes(hardware) / sizeof(int);
        in.flagSlots
            = prefixEntries < StreamKFlagElements ? StreamKFlagElements - prefixEntries : 0;
        in.workspaceBytes   = problem.workspaceSize();
        in.partialTileBytes = partialTileSize(1);
        // Without a hip AMDGPU and its analytical hardware there is no origami
        // input for the static grid, so every tile stays whole.
        auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
        if((in.allowSplit || in.allowParallel) && hipAMDGPU != nullptr
           && hipAMDGPU->analyticalHardware != nullptr)
        {
            // The reduction static StreamK selects, and its parallel grid; it
            // skips the tree-fixup bounds and the flag-region clamp for parallel.
            if(in.allowParallel)
                in.parallelSelected
                    = getSKReduction(problem, hardware) == origami::reduction_t::parallel;
            if(in.parallelSelected)
                in.parallelGrid = selectStaticGrid(
                    *this, problem, hardware, origami::reduction_t::parallel, nullptr);
            if(in.allowSplit)
            {
                // Static StreamK's tree-reduction grid, through the fallback that
                // keeps its tiles whole: the tree-fixup bounds
                // (getPersistentGridImpl()). computeSplit() checks the partials
                // of the split it keeps against the workspace.
                const size_t grid = selectStaticGrid(
                    *this, problem, hardware, origami::reduction_t::tree, nullptr);
                in.staticGrid = StreamK::exceedsTreeFixupBounds(
                                    tiles, in.itersPerTile, grid, threadsPerWorkGroup())
                                    ? tiles
                                    : grid;
            }
        }
        return StreamK::Dynamic::computeSplit(in);
    }

    StreamK::Dynamic::KernelArguments ContractionSolution::resolveStreamKDynamicSplit(
        Problem const& problem, Hardware const& hardware, size_t tiles, bool effectiveDynamic) const
    {
        if(!StreamK::Dynamic::usesQueue(sizeMapping, effectiveDynamic))
            return {};
        return streamKDynamicDecomposition(problem, hardware, tiles);
    }

    bool ContractionSolution::streamKDynamicSizesPartials(bool effectiveDynamic) const
    {
        return StreamK::Dynamic::usesQueue(sizeMapping, effectiveDynamic)
               && !handwrittenCustomKernel();
    }

    origami::reduction_t ContractionSolution::streamKLaunchReduction(
        Problem const&                           problem,
        Hardware const&                          hardware,
        StreamK::Dynamic::KernelArguments const* dynamicSplit) const
    {
        return dynamicSplit != nullptr ? dynamicSplit->reduction()
                                       : getSKReduction(problem, hardware);
    }

    // Single source of truth for the StreamK launch decisions. The reduction, grid,
    // and workspace/DP fallback computed here are the values solve() launches with:
    // solve() reads them straight out of the returned snapshot into StreamKSettings
    // and applies no further StreamK sizing of its own. Existing helpers
    // (streamK5EffectiveDynamic, getSKReduction, getPersistentGridImpl, partialTileSize) are
    // reused rather than re-derived.
    //
    // Two mirrors here must be kept in sync with code elsewhere:
    //   * the reserve-or-not workspace rule below duplicates the one in
    //     ContractionSolution::requiredWorkspaceSize(), which is what the caller
    //     allocates from;
    //   * skTiles/skSplit/totalItems duplicate the kernel-arg packing in makeArgs();
    //     the dynamic path reads streamKDynamicDecomposition(), as makeArgs() does.
    //
    // The partials-workspace guard reserves partialTileSize(dynamicPartialsSlots)
    // when the dynamic path splits tiles, and otherwise iff (reduction==parallel ||
    // StreamK::straddlesTiles(itersPerTile, grid, tiles)), sized as
    // partialTileSize(grid).
    StreamK::Decisions
        ContractionSolution::computeStreamKDecisions(Problem const&  problem,
                                                     Hardware const& hardware) const
    {
        StreamK::Decisions d;
        if(!sizeMapping.isStreamK())
            return d;

        if(usesStreamKSpatialCluster())
        {
            const auto launch = resolveClusteredStreamKSettings(problem, hardware);
            d.clusterSchedule = launch.clusterSchedule;
            const auto& cluster = d.clusterSchedule;
            d.reduction = launch.reduction;
            d.tiles = launch.totalTiles;
            d.selectedGrid = launch.selectedGrid;
            d.skGridPreFallback = cluster.gridBeforeFallback;
            StreamK::Static::KernelArguments staticStreamkArgs;
            staticStreamkArgs.skTiles    = cluster.split.args.skTiles;
            staticStreamkArgs.itersPerWG = cluster.split.args.itersPerWG;
            staticStreamkArgs.grid       = static_cast<uint32_t>(launch.grid);
            d.slots.words = staticStreamkArgs;
            d.dpOnly = cluster.wholeBlocksOnly;
            d.streamKDP = Debug::Instance().useStreamKDataParrallel();
            d.partialsPresent = cluster.partialSlots != 0;
            d.workspaceAllocated = launch.workspaceBytes != 0;
            d.requiredWorkspaceBytes = launch.workspaceBytes;
            d.idealWorkspaceBytes = cluster.idealWorkspaceBytes;
            d.givenWorkspaceBytes = problem.workspaceSize();
            d.workspaceDPFallbackFired = cluster.workspaceFallback;
            d.treeBoundsFallbackFired = cluster.treeBoundsFallback;
            d.clusterDPGridClamped = launch.clusterGridClamp;
            d.fixedGridUsed = cluster.fixedGridUsed;
            return d;
        }

        const size_t tiles = problem.getNumTiles(sizeMapping, 1);
        d.tiles            = tiles;

        const bool effectiveDynamic
            = (sizeMapping.hasHybridAssignment()) ? streamK5EffectiveDynamic(problem, hardware) : false;
        d.effectiveDynamic = effectiveDynamic;

        const bool isDynamic = StreamK::Dynamic::usesQueue(sizeMapping, effectiveDynamic);
        d.isDynamic          = isDynamic;

        const StreamK::Dynamic::KernelArguments dyn
            = resolveStreamKDynamicSplit(problem, hardware, tiles, effectiveDynamic);

        // Reduction strategy, as the launch settings pick it.
        origami::reduction_t reduction
            = streamKLaunchReduction(problem, hardware, isDynamic ? &dyn : nullptr);

        // Grid -- reuses getPersistentGridImpl (same call solve() makes), and captures the
        // fixed-grid / tree-bounds fallbacks plus the pre-tree-bounds "selected"
        // grid via the optional out-params.
        bool         fixedGridUsed  = false;
        bool         treeBounds     = false;
        bool         clusterDPClamp = false;
        size_t       selectedGrid   = 0;
        const size_t gridInitial    = getPersistentGridImpl(*this,
                                                 problem,
                                                 hardware,
                                                 tiles,
                                                 reduction,
                                                 sizeMapping.hasHybridAssignment() ? &effectiveDynamic
                                                                          : nullptr,
                                                 &fixedGridUsed,
                                                 &treeBounds,
                                                 &clusterDPClamp,
                                                 &selectedGrid,
                                                 isDynamic ? &dyn : nullptr);
        d.selectedGrid            = selectedGrid;
        d.skGridPreFallback       = gridInitial;
        d.fixedGridUsed           = fixedGridUsed;
        d.treeBoundsFallbackFired = treeBounds;
        d.clusterDPGridClamped    = clusterDPClamp;

        size_t grid = gridInitial;

        const bool streamKDP   = Debug::Instance().useStreamKDataParrallel();
        const bool forceDPOnly = sizeMapping.isPersistentDataParallel();
        d.streamKDP            = streamKDP;
        d.forceDPOnly          = forceDPOnly;
        // Same predicate the packers and resolveStreamKSettings() use on the
        // same pre-fallback grid; it keeps the workspace guard from firing.
        const bool uniformOrderDP = streamKUniformOrderDataParallel(
            problem, hardware, tiles, grid, &effectiveDynamic);

        d.numQueues           = StreamK::Dynamic::bakedQueueCount(hardware);
        d.givenWorkspaceBytes = problem.workspaceSize();

        // Same clamped value makeArgs() packs and the reserve-or-not rule keys
        // on; also reused by the skTiles / skSplit mirror further down.
        const size_t itersPerTile = std::max(size_t{1}, problem.getItersPerTile(sizeMapping));

        // Workspace / DP fallback. The dynamic path reserves one partial tile per
        // part of a split tile, already fitted to the workspace, and none for
        // whole tiles (see streamKDynamicSizesPartials()); otherwise reserve iff
        // (reduction==parallel || the grid can straddle a tile), sized by grid.
        // requiredWorkspaceSize() and resolveStreamKSettings() apply the grid rule
        // separately, so change all three together.
        size_t idealWorkspace = 0;
        bool   needPartials   = false;
        if(streamKDynamicSizesPartials(effectiveDynamic))
        {
            needPartials   = dyn.partialSlots() > 0;
            idealWorkspace = partialTileSize(dyn.partialSlots());
        }
        else
        {
            // As resolveStreamKSettings() and requiredWorkspaceSize() do: the
            // fallback below must see the reduction the launch will use.
            reduction = StreamK::reconcileReduction(reduction, grid, tiles);
            if(grid > 0
               && (reduction == origami::reduction_t::parallel
                   || (StreamK::straddlesTiles(itersPerTile, grid, tiles) && !streamKDP
                       && !forceDPOnly && !uniformOrderDP)))
            {
                needPartials = true;
                // The workspace holds the partial tiles only. The per-XCD work-queue
                // counters live at the base of the flag buffer (AddressFlags), not
                // here, so they need no room in it.
                idealWorkspace = partialTileSize(grid);
                if(idealWorkspace > problem.workspaceSize())
                {
                    reduction                  = origami::reduction_t::tree;
                    grid                       = tiles;
                    d.workspaceDPFallbackFired = true;
                }
            }
        }

        d.reduction              = reduction;
        d.idealWorkspaceBytes    = idealWorkspace;
        d.requiredWorkspaceBytes = (needPartials && !d.workspaceDPFallbackFired) ? idealWorkspace : 0;
        d.workspaceAllocated     = d.requiredWorkspaceBytes > 0;
        d.dpOnly                 = streamKDP || forceDPOnly || d.workspaceDPFallbackFired;

        // skTiles / skSplit / totalItems -- mirror the kernel-arg packing in
        // makeArgs, using the FINAL (post-fallback) grid and reduction.
        if(isDynamic)
        {
            d.slots.words = dyn;
        }
        else
        {
            // Reuse the shared static-split helper rather than repeating its
            // arithmetic: the launch packs skTiles from exactly this call, so the
            // report cannot drift from it.
            AMDGPU const*            pAMDGPU   = dynamic_cast<AMDGPU const*>(&hardware);
            const int                fullTiles = pAMDGPU ? pAMDGPU->skFullTiles : 1;
            const StreamK::Static::Split split
                = (reduction == origami::reduction_t::parallel && tiles > 0)
                      ? StreamK::Static::computeParallelReductionSplit(
                          tiles, itersPerTile, grid, skKGranularity())
                      : StreamK::Static::computeSplit(tiles,
                                                      itersPerTile,
                                                      grid,
                                                      fullTiles,
                                                      forceDPOnly || uniformOrderDP,
                                                      skKGranularity());

            StreamK::Static::KernelArguments staticStreamkArgs;
            staticStreamkArgs.skTiles    = split.args.skTiles;
            staticStreamkArgs.itersPerWG = split.args.itersPerWG;
            d.slots.words  = staticStreamkArgs;
        }
        d.setGrid(grid);

        // Sizes the workspace above on the dynamic path.
        d.dynamicPartialsSlots = dyn.partialSlots();

        d.partialsPresent = d.skTiles() > 0;
        return d;
    }

    void ContractionSolution::printStreamKLaunchSummary(std::ostream&           os,
                                                        Problem const&          problem,
                                                        StreamK::Decisions const& d) const
    {
        // Everything printed below already lives in the snapshot, so the problem is
        // currently unused. It stays in the signature because a launch summary is
        // naturally reported per (solution, problem) pair and the obvious next
        // additions -- the GEMM sizes, transposes, and problem-level StreamK params
        // -- are only reachable from here; keeping it avoids churning every call
        // site and every test when one of those is added.
        (void)problem;
        auto reductionStr = [](origami::reduction_t r) {
            return r == origami::reduction_t::parallel ? "parallel(DP)" : "tree";
        };
        // Which fallback (if any) turned the initially-selected grid into the
        // final launch grid. Reported alongside selectedGrid vs grid().
        // Ordered latest-clamp-wins for the non-cluster path: the workspace-DP
        // fallback runs last (in computeStreamKDecisions, after getPersistentGridImpl
        // returns), and the tree-bounds fallback runs after the persistentFixedGrid
        // override. clusterDPMulticast is set only by spatial-cluster StreamK when its
        // cluster-sized physical grid differs from selectedGrid; that sizing runs
        // before the path's own tree-bounds and workspace fallbacks.
        const char* gridChangedBy = "none";
        if(d.workspaceDPFallbackFired)
            gridChangedBy = "workspaceDP";
        else if(d.clusterDPGridClamped)
            gridChangedBy = "clusterDPMulticast";
        else if(d.treeBoundsFallbackFired)
            gridChangedBy = "treeBounds";
        else if(d.fixedGridUsed)
            gridChangedBy = "fixedGrid";

        // Which mechanism (if any) makes this launch data-parallel-only. More than
        // one can be set at once (e.g. the debug override on a force-DP-only
        // kernel), so the ladder reports the most specific explanation first:
        // the compile-time kernel param, then the process-wide debug override,
        // then the runtime workspace fallback -- from "this kernel is always DP"
        // to "this particular launch had to give up on StreamK".
        const char* dpOnlySource = "none";
        if(d.forceDPOnly)
            dpOnlySource = "forceDPOnly(param)";
        else if(d.streamKDP)
            dpOnlySource = "streamKDP(debug)";
        else if(d.workspaceDPFallbackFired)
            dpOnlySource = "workspaceDP(runtime)";

        // Human-readable byte annotation, e.g. "1245184 (1.19 MiB)". SIZE_MAX is
        // reported as "unbounded": that is ContractionProblem's default workspace
        // size (see ContractionProblem.hpp m_workspaceSize), meaning
        // setWorkspaceSize() was never called and the workspace is uncapped, so
        // printing it as a byte count would be nonsense.
        auto humanUnit = [](size_t bytes) -> std::string {
            static const char* units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
            double              v      = static_cast<double>(bytes);
            int                 u      = 0;
            while(v >= 1024.0 && u < 4)
            {
                v /= 1024.0;
                ++u;
            }
            std::ostringstream o;
            if(u == 0)
                o << bytes << " B";
            else
            {
                o.setf(std::ios::fixed);
                o.precision(2);
                o << v << " " << units[u];
            }
            return o.str();
        };
        auto fmtBytes = [&](size_t bytes) -> std::string {
            std::ostringstream o;
            o << bytes << " (" << humanUnit(bytes) << ")";
            return o.str();
        };
        auto fmtGiven = [&](size_t bytes) -> std::string {
            if(bytes == std::numeric_limits<size_t>::max())
                return "unbounded";
            return fmtBytes(bytes);
        };

        // Output shape: one header line carrying the fixed token
        // "TensileLite::StreamK LAUNCH SUMMARY" and the kernel name, followed by
        // labeled sections. Each section header sits on its own line and its
        // fields are indented beneath it as "key = value" pairs, one per line,
        // with the '=' column-aligned within the section. Keep the header token
        // and the field key spellings stable: log scrapers and the substring
        // assertions in tests/StreamKLaunchSummary_test.cpp match on them.
        //
        // 'field' prints one indented, '='-aligned pair. 'width' is the per-section
        // key column width chosen so every '=' in that section lines up.
        auto field = [&os](int width, const char* key, std::string const& value) {
            os << "    " << std::left << std::setw(width) << key << " = " << value << "\n";
        };
        auto yn = [](bool b) -> std::string { return b ? "yes" : "no"; };

        os << "TensileLite::StreamK LAUNCH SUMMARY  kernel='" << this->kernelName << "'\n";

        os << "  TileProcessingStrategy=" << toString(sizeMapping.tileProcessingStrategy)
           << " WorkAssignment=" << toString(sizeMapping.workAssignment)
           << " EffectiveWorkAssignment=" << (d.isDynamic ? "DynamicWorkQueue" : "StaticGrid") << "\n";
        os << "  mode:\n";
        field(9, "reduction", reductionStr(d.reduction));
        field(9, "isDynamic", yn(d.isDynamic));

        if(d.clusterSchedule.enabled)
        {
            const auto& cluster = d.clusterSchedule;
            os << "  spatial cluster (PersistentLoopArgsVersion=2):\n";
            field(22, "selectedPhysicalWGs", std::to_string(d.selectedGrid));
            field(22, "physicalWGs", std::to_string(cluster.physicalGrid));
            field(22, "logicalClusters", std::to_string(d.grid()));
            field(22, "spatialBlocks", std::to_string(cluster.blocks));
            field(22, "realTiles", std::to_string(d.tiles));
            field(22, "itersPerBlock", std::to_string(cluster.itersPerTile));
            field(22, "parallelSplits", std::to_string(cluster.parallelSplits));
            field(22, "skBlocks", std::to_string(cluster.split.args.skTiles));
            field(22, "skItersPerCluster", std::to_string(cluster.split.args.itersPerWG));
            field(22, "extraIters", std::to_string(cluster.split.extraIters));
            field(22, "physicalPartialSlots", std::to_string(cluster.partialSlots));
            field(22, "flagEntries", std::to_string(cluster.flagEntries));
            field(22, "fallback", cluster.fallbackReason.empty() ? "none" : cluster.fallbackReason);
        }

        os << "  grid:\n";
        field(11, "selected", std::to_string(d.selectedGrid));
        field(11, "final", std::to_string(d.grid()));
        field(11, "changedBy", gridChangedBy);
        // preFallback is only interesting when the tree-bounds fixup inside
        // getPersistentGridImpl, or spatial-cluster grid sizing, already moved the
        // grid away from what was selected, before the workspace-DP fallback.
        if(d.skGridPreFallback != d.selectedGrid)
            field(11, "preFallback", std::to_string(d.skGridPreFallback));

        os << "  tiles:\n";
        field(10, "tiles", std::to_string(d.tiles));
        field(10, "skTiles", std::to_string(d.skTiles()));
        field(10, "skSplit", std::to_string(d.skSplit()));
        field(10, "totalItems", std::to_string(d.totalItems()));
        field(10, "partials", yn(d.partialsPresent));

        os << "  workspace:\n";
        field(9, "allocated", yn(d.workspaceAllocated));
        field(9, "required", fmtBytes(d.requiredWorkspaceBytes));
        field(9, "ideal", fmtBytes(d.idealWorkspaceBytes));
        field(9, "given", fmtGiven(d.givenWorkspaceBytes));

        os << "  dp-only:\n";
        field(11, "dpOnly", yn(d.dpOnly));
        field(11, "source", dpOnlySource);
        field(11, "forceDPOnly", yn(d.forceDPOnly));
        field(11, "streamKDP", yn(d.streamKDP));

        // Work-queue fields describe the per-XCD dynamic work-queue synchronizer,
        // which only exists on the dynamic path (SK4, or SK5 resolved dynamic).
        // On non-dynamic paths (SK3 / SK5-static / parallel-DP / dp-only) these
        // values are meaningless, so they are printed as NA rather than a
        // misleading number. Gated on the SAME isDynamic predicate solve() uses;
        // the struct still holds the raw counts.
        os << "  work-queue:\n";
        if(d.isDynamic)
        {
            field(20, "numQueues(NUM_XCD)", std::to_string(d.numQueues));
            field(20, "dynamicPartialsSlots", std::to_string(d.dynamicPartialsSlots));
        }
        else
        {
            os << "    NA (work-queues not used)\n";
        }

        os << "  fallbacks:\n";
        field(19, "fixedGrid", yn(d.fixedGridUsed));
        field(19, "workspaceDPFallback", yn(d.workspaceDPFallbackFired));
        field(19, "treeBoundsFallback", yn(d.treeBoundsFallbackFired));
        field(19, "clusterDPMulticast", yn(d.clusterDPGridClamped));
    }

    float ContractionSolution::computeGranularity(float x)
    {
        return x / ceil(x);
    }

    ContractionSolution::Granularities
        ContractionSolution::computeGranularities(Hardware const& hardware,
                                                  double          M,
                                                  double          N,
                                                  double          K,
                                                  double          NumBatches,
                                                  uint32_t        autoGsuVal) const
    {
        ContractionSolution::Granularities granularities;

        double MT0 = sizeMapping.macroTile.x;
        double MT1 = sizeMapping.macroTile.y;

        AMDGPU const* pAMDGPU = dynamic_cast<AMDGPU const*>(&hardware);
        assert(pAMDGPU);

        double NumCUs        = pAMDGPU->computeUnitCount;
        double wavefrontSize = pAMDGPU->wavefrontSize;
        double simdPerCu     = pAMDGPU->simdPerCu;

        double GlobalSplitU = autoGsuVal;
        double LocalSplitU  = sizeMapping.workGroupSize.z;

        granularities.MT0 = MT0;
        granularities.MT1 = MT1;
        granularities.GSU = GlobalSplitU;
        granularities.LSU = LocalSplitU;
        granularities.CUs = NumCUs;

        granularities.numTiles0 = M / MT0;
        granularities.numTiles1 = N / MT1;

        granularities.tile0Granularity = computeGranularity(granularities.numTiles0);
        granularities.tile1Granularity = computeGranularity(granularities.numTiles1);

        granularities.tilesPerCu
            = (NumBatches * ceil(granularities.numTiles0) * ceil(granularities.numTiles1))
              / (NumCUs / GlobalSplitU / LocalSplitU);

        granularities.totalTiles    = ceil(granularities.numTiles0) * ceil(granularities.numTiles1);
        granularities.natTilesPerCu = NumBatches * granularities.totalTiles / NumCUs;
        granularities.suTilesPerCu  = (granularities.totalTiles * GlobalSplitU) / NumCUs;
        granularities.suCuGranularity = computeGranularity(granularities.suTilesPerCu);

        granularities.waveGranularity = std::min(
            1.00,
            static_cast<double>(floor(granularities.tilesPerCu + 1.0) * sizeMapping.workGroupSize.x
                                * sizeMapping.workGroupSize.y * sizeMapping.workGroupSize.z)
                / pAMDGPU->wavefrontSize / pAMDGPU->simdPerCu);

        granularities.waves
            = ceil((sizeMapping.workGroupSize.x * sizeMapping.workGroupSize.y) / wavefrontSize);

        granularities.suWavesPerSimdx2
            = (granularities.suTilesPerCu * granularities.waves) / (2 * simdPerCu);
        granularities.suWaveGranularity
            = granularities.suWavesPerSimdx2 * ceil(granularities.suWavesPerSimdx2);

        double nat_tiles_per_cu
            = NumBatches * ceil(granularities.numTiles0) * ceil(granularities.numTiles1) / NumCUs;
        granularities.natCuGranularity = ceil(nat_tiles_per_cu) * ceil(nat_tiles_per_cu) / NumCUs;

        granularities.cuGranularity = computeGranularity(granularities.tilesPerCu);

        granularities.totalGranularity
            = granularities.tile0Granularity * granularities.tile1Granularity
              * granularities.cuGranularity * granularities.waveGranularity;

        granularities.totalTileAwareGranularity
            = granularities.tile0Granularity * granularities.tile1Granularity
              * granularities.suCuGranularity * granularities.suWaveGranularity;

        return granularities;
    }

    ContractionSolution::ProjectedPerformance
        ContractionSolution::projectedPerformance(Problem const&  problem,
                                                  Hardware const& hardware) const
    {
        ProjectedPerformance pp;

        double M = 1.0, N = 1.0;
        if(problem.freeIndicesA().size() > 1 || sizeMapping.packBatchDims & 0x1)
        {
            std::vector<size_t> packedIndices
                = generatePackedIndicesA(problem, sizeMapping.packBatchDims);
            for(auto pi = packedIndices.begin(); pi != packedIndices.end(); pi++)
                M *= problem.a().sizes()[*pi];
        }
        else
            M = problem.freeSizeA(0);

        if(problem.freeIndicesB().size() > 1 || sizeMapping.packBatchDims & 0x2)
        {
            std::vector<size_t> packedIndices
                = generatePackedIndicesB(problem, sizeMapping.packBatchDims);
            for(auto pi = packedIndices.begin(); pi != packedIndices.end(); pi++)
                N *= problem.b().sizes()[*pi];
        }
        else
            N = problem.freeSizeB(0);

        double NumBatches = 1;
        if(sizeMapping.packBatchDims == 0)
        {
            for(size_t i = 0; i < problem.batchIndices().size(); i++)
                NumBatches *= problem.batchSize(i);
        }
        double K = problem.boundSize(0); // TODO - fix for multiple summations

        pp.granularities = ContractionSolution::computeGranularities(
            hardware, M, N, K, NumBatches, calculateAutoGSU(problem, &hardware));

        auto it = ideals.begin();

        int    closestKMeasure     = std::numeric_limits<int>::max();
        double closestKPerformance = 0.0;

        while(it != ideals.end())
        {
            int myK       = it->first;
            int myMeasure = std::abs(myK - K);
            if(myMeasure < closestKMeasure)
            {
                closestKMeasure     = myMeasure;
                closestKPerformance = it->second;
            }
            it++;
        }

        double MT0    = pp.granularities.MT0;
        double MT1    = pp.granularities.MT1;
        double NumCUs = pp.granularities.CUs;

        double GlobalSplitU         = pp.granularities.GSU;
        double IdealGranularityPerf = closestKPerformance;

        pp.staticModel = staticPerformanceModel(
            M, N, K, NumBatches, MT0, MT1, NumCUs, pp.granularities.totalGranularity, GlobalSplitU);

        pp.speedGFlops = IdealGranularityPerf * pp.granularities.totalGranularity;
        pp.CUs         = NumCUs;

        return pp;
    }

    double ContractionSolution::calculateDimensionM(Problem const& problem) const
    {
        double M = 1.0;
        if(problem.freeIndicesA().size() > 1 || sizeMapping.packBatchDims & 0x1)
        {
            std::vector<size_t> packedIndices
                = generatePackedIndicesA(problem, sizeMapping.packBatchDims);
            for(auto pi = packedIndices.begin(); pi != packedIndices.end(); pi++)
                M *= problem.a().sizes()[*pi];
        }
        else
        {
            M = problem.freeSizeA(0);
        }
        return M;
    }

    double ContractionSolution::calculateDimensionN(Problem const& problem) const
    {
        double N = 1.0;
        if(problem.freeIndicesB().size() > 1 || sizeMapping.packBatchDims & 0x2)
        {
            std::vector<size_t> packedIndices
                = generatePackedIndicesB(problem, sizeMapping.packBatchDims);
            for(auto pi = packedIndices.begin(); pi != packedIndices.end(); pi++)
                N *= problem.b().sizes()[*pi];
        }
        else
            N = problem.freeSizeB(0);
        return N;
    }

    double ContractionSolution::calculateNumBatches(Problem const& problem) const
    {
        double NumBatches = 1;
        if(sizeMapping.packBatchDims == 0)
        {
            for(size_t i = 0; i < problem.batchIndices().size(); i++)
                NumBatches *= problem.batchSize(i);
        }
        return NumBatches;
    }

    origami::data_type_t ContractionSolution::getOrigamiDatatype(Problem const& problem) const
    {
        return datatypeToAnalyticalDatatype(problem.computeInputTypeA());
    }

    std::ostream& operator<<(std::ostream&                                      stream,
                             ContractionSolution::StaticPerformanceModel const& spm)
    {
        return stream << " memReadBytesA=" << spm.memReadBytesA
                      << " memReadBytesB=" << spm.memReadBytesB
                      << " memReadBytesC=" << spm.memReadBytesC
                      << " memWriteBytesD=" << spm.memWriteBytesD;
    }

    std::ostream& operator<<(std::ostream&                                    stream,
                             ContractionSolution::ProjectedPerformance const& pp)
    {
        return stream << " numTiles0=" << pp.granularities.numTiles0
                      << " numTiles1=" << pp.granularities.numTiles1
                      << " tilesPerCu=" << pp.granularities.tilesPerCu

                      << " totalGranularity=" << pp.granularities.totalGranularity
                      << " tile0Granularity=" << pp.granularities.tile0Granularity
                      << " tile1Granularity=" << pp.granularities.tile1Granularity
                      << " cuGranularity=" << pp.granularities.cuGranularity
                      << " waveGranularity=" << pp.granularities.waveGranularity

                      << " speedGFlops=" << pp.speedGFlops

                      << " staticModel=[ " << pp.staticModel << " ]";
    }

    std::ostream& operator<<(std::ostream& stream, BufferLoadCheckPacket const& st)
    {
        return stream << " shiftPtrElemA=" << st.shiftPtrElemA
                      << " shiftPtrElemB=" << st.shiftPtrElemB << " depthUorMT0=" << st.depthUorMT0
                      << " depthUorMT1=" << st.depthUorMT1;
    }

    std::ostream& operator<<(std::ostream& stream, GL2PrefetchSAddrCheckPacket const& st)
    {
        return stream << " tluA=" << st.tluA << " tluB=" << st.tluB << " depthUA=" << st.depthUA
                      << " depthUB=" << st.depthUB << " clusterMT0=" << st.clusterMT0
                      << " clusterMT1=" << st.clusterMT1 << " depthU=" << st.depthU
                      << " matrixInstK=" << st.matrixInstK << " mxBlockA=" << st.mxBlockA
                      << " mxBlockB=" << st.mxBlockB << " mxBlockFreeA=" << st.mxBlockFreeA
                      << " mxBlockFreeB=" << st.mxBlockFreeB << " metadata=" << st.metadata
                      << " tluMetadata=" << st.tluMetadata
                      << " depthUMetadata=" << st.depthUMetadata
                      << " clusterMTMetadata=" << st.clusterMTMetadata;
    }
} // namespace TensileLite
