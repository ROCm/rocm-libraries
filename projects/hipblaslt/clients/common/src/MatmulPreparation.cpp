// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipblaslt/client/MatmulPreparation.hpp>
#include <hipblaslt_benchmark/benchmark_stats.hpp>

#include "hipblaslt_datatype2string.hpp"
#include "utility.hpp"
#include "w4a16_datagen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hipblaslt::client
{
    namespace
    {
        size_t divideRoundUp(size_t value, size_t divisor)
        {
            return value / divisor + static_cast<size_t>(value % divisor != 0);
        }

        roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan
            mxScaleStoragePlan(const MatmulMatrix&                           matrix,
                               size_t                                        blockAxis,
                               size_t                                        blockSize,
                               hipblaslt::hostnumerics::MxScaleStorageLayout physicalLayout)
        {
            const size_t                blockedExtent = matrix.layout.shape()[blockAxis];
            const size_t                freeExtent    = matrix.layout.shape()[1 - blockAxis];
            const std::array<size_t, 2> naturalShape
                = blockAxis == 0
                          || physicalLayout
                                 == hipblaslt::hostnumerics::MxScaleStorageLayout::Tile32x8
                          || physicalLayout
                                 == hipblaslt::hostnumerics::MxScaleStorageLayout::Tile128x4
                      ? std::array<size_t, 2>{freeExtent, divideRoundUp(blockedExtent, blockSize)}
                      : std::array<size_t, 2>{divideRoundUp(blockedExtent, blockSize), freeExtent};
            using hipblaslt::hostnumerics::MxScaleStorageLayout;
            using roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan;
            switch(physicalLayout)
            {
            case MxScaleStorageLayout::Natural:
            // Generation writes natural {MN, K blocks} storage; mxScaleBytesForDevice shuffles it
            // into 128x4 tiles.
            case MxScaleStorageLayout::Tile128x4:
                return MxScaleStoragePlan::natural(naturalShape);
            case MxScaleStorageLayout::Tile32x8:
                return MxScaleStoragePlan::tile32x8(naturalShape);
            case MxScaleStorageLayout::FastDimensionTiles:
                if(blockSize != 16 && blockSize != 32 && blockSize != 128)
                    throw std::runtime_error(
                        "Fast dimension scale tiles require a block size of 16, 32 or 128.");
                return MxScaleStoragePlan::fastDimensionTiles(naturalShape, 128 / blockSize);
            }
            throw std::runtime_error("Invalid MX scale storage layout.");
        }
        bool uncheckedHplBenchmark(const Arguments& arguments, bool checksOutput)
        {
            return arguments.timing && arguments.initialization == hipblaslt_initialization::hpl
                   && arguments.batch_mode == HIPBLASLT_BATCH_MODE_STRIDED && !arguments.dump_matrix
                   && !checksOutput;
        }
    } // namespace

    bool needsMatmulHostC(const Arguments& arguments, bool checksOutput)
    {
        // Some kernels test beta's bits, after applying scaleC. Negative zero can load C.
        const auto positiveZero = [](double value) { return value == 0.0 && !std::signbit(value); };
        return !positiveZero(arguments.beta) || !positiveZero(arguments.betai) || arguments.scaleC
               || arguments.c_equal_d || !uncheckedHplBenchmark(arguments, checksOutput);
    }

    bool canGenerateDenseHplInputs(const Arguments&               arguments,
                                   std::span<const MatmulProblem> problems,
                                   bool                           checksOutput)
    {
        if(!uncheckedHplBenchmark(arguments, checksOutput) || arguments.ulp_check
           || std::isnan(arguments.alpha) || std::isnan(arguments.alphai) || arguments.swizzle_a
           || arguments.swizzle_b || arguments.scaleA != hipblaslt_scaling_format::none
           || arguments.scaleB != hipblaslt_scaling_format::none)
            return false;
        const auto supported = [](const MatmulMatrix& matrix) {
            const auto& shape = matrix.layout.shape();
            return (matrix.apiType == HIP_R_32F || matrix.apiType == HIP_R_16BF)
                   && matrix.allocationElements > 0
                   && matrix.allocationElements == shape.elementCount()
                   && matrix.layout
                          == roc::hostnumerics::Layout::contiguousFirstDimensionFastest(shape);
        };
        return std::ranges::all_of(problems, [&](const auto& problem) {
            return supported(problem.a) && supported(problem.b);
        });
    }

    bool supportsMatmulSwizzle(hipDataType dataType)
    {
        switch(dataType)
        {
        case HIP_R_16BF:
        case HIP_R_16F:
        case HIP_R_8F_E4M3_FNUZ:
        case HIP_R_4F_E2M1:
        case HIP_R_6F_E2M3:
        case HIP_R_6F_E3M2:
            return true;
        default:
            return false;
        }
    }

    hipblasLtOrder_t matmulOrderForDataType(hipDataType dataType)
    {
        switch(dataType)
        {
        case HIP_R_16F:
        case HIP_R_16BF:
            return HIPBLASLT_ORDER_COL16_4R8;
        case HIP_R_8F_E4M3_FNUZ:
            return HIPBLASLT_ORDER_COL16_4R16;
        case HIP_R_4F_E2M1:
            return HIPBLASLT_ORDER_COL16_4R32;
        case HIP_R_6F_E2M3:
        case HIP_R_6F_E3M2:
            return HIPBLASLT_ORDER_COL256_R128_EXT;
        default:
            throw std::runtime_error("Unsupported datatype for a swizzled matmul layout.");
        }
    }

    hipblasLtMatmulMatrixScale_t matmulScaleMode(hipblaslt_scaling_format format)
    {
        switch(format)
        {
        case hipblaslt_scaling_format::Vector:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        case hipblaslt_scaling_format::Block_128_UE8M0:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT;
        case hipblaslt_scaling_format::Block_32_UE8M0:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        case hipblaslt_scaling_format::Block_16_UE8M0:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT;
        case hipblaslt_scaling_format::Block_32_UE4M3:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT;
        case hipblaslt_scaling_format::Block_16_UE4M3:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        case hipblaslt_scaling_format::Block_32_UE5M3:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT;
        case hipblaslt_scaling_format::Block_16_UE5M3:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
        case hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
        case hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
        case hipblaslt_scaling_format::none:
        case hipblaslt_scaling_format::Scalar:
            return HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        default:
            if(isW4A16Scaling(format))
                return static_cast<hipblasLtMatmulMatrixScale_t>(format);
            throw std::invalid_argument("Invalid hipBLASLt matrix scaling format.");
        }
    }

    hipblaslt_ext::GemmEpilogue makeExtEpilogue(const Arguments&     arguments,
                                                const MatmulProblem& problem,
                                                hipblasLtEpilogue_t  mode)
    {
        hipblaslt_ext::GemmEpilogue epilogue;
        epilogue.setMode(mode);
        epilogue.setAct0(arguments.activation_arg1);
        epilogue.setAct1(arguments.activation_arg2);
        if(arguments.bias_vector)
            epilogue.setBiasDataType(arguments.bias_type);
        if(problem.auxiliary)
        {
            const auto& auxiliary = *problem.auxiliary;
            const auto  ld        = auxiliary.leadingDimension();
            auto        stride    = auxiliary.batchStride();
            if(ld > std::numeric_limits<int>::max())
                throw std::overflow_error(
                    "Auxiliary leading dimension exceeds the GemmEpilogue range.");
            if(stride > std::numeric_limits<int>::max())
            {
                // A zero stride asks the extension to compute the packed stride in 64 bits.
                if(stride != ld * auxiliary.columns())
                    throw std::overflow_error(
                        "Auxiliary batch stride exceeds the GemmEpilogue range.");
                stride = 0;
            }
            epilogue.setAuxDataType(arguments.aux_type);
            epilogue.setAuxLeadingDimension(static_cast<int>(ld));
            epilogue.setAuxBatchStride(static_cast<int>(stride));
        }
        epilogue.setScalingAType(matmulScaleMode(arguments.scaleA));
        epilogue.setScalingBType(matmulScaleMode(arguments.scaleB));
        return epilogue;
    }

    hipblasLtEpilogue_t matmulEpilogue(const Arguments& arguments)
    {
        hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_DEFAULT;
        switch(arguments.activation_type)
        {
        case hipblaslt_activation_type::relu:
            epilogue
                = arguments.bias_vector ? HIPBLASLT_EPILOGUE_RELU_BIAS : HIPBLASLT_EPILOGUE_RELU;
            break;
        case hipblaslt_activation_type::gelu:
            epilogue
                = arguments.bias_vector ? HIPBLASLT_EPILOGUE_GELU_BIAS : HIPBLASLT_EPILOGUE_GELU;
            break;
        case hipblaslt_activation_type::swish:
            epilogue = arguments.bias_vector ? HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT
                                             : HIPBLASLT_EPILOGUE_SWISH_EXT;
            break;
        case hipblaslt_activation_type::clamp:
            epilogue = arguments.bias_vector ? HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT
                                             : HIPBLASLT_EPILOGUE_CLAMP_EXT;
            break;
        case hipblaslt_activation_type::none:
        case hipblaslt_activation_type::sigmoid:
            // hipBLASLt has no sigmoid epilogue. Preserve the existing client
            // behavior: sigmoid selects no activation but may still select bias.
            if(arguments.bias_vector)
                epilogue = HIPBLASLT_EPILOGUE_BIAS;
            break;
        default:
            throw std::invalid_argument("Invalid hipBLASLt activation type.");
        }

        if(arguments.gradient)
        {
            switch(epilogue)
            {
            case HIPBLASLT_EPILOGUE_BIAS:
                if(arguments.bias_source == hipblaslt_bias_source::a)
                    epilogue = HIPBLASLT_EPILOGUE_BGRADA;
                else if(arguments.bias_source == hipblaslt_bias_source::b)
                    epilogue = HIPBLASLT_EPILOGUE_BGRADB;
                break;
            case HIPBLASLT_EPILOGUE_GELU:
                epilogue = HIPBLASLT_EPILOGUE_DGELU;
                break;
            case HIPBLASLT_EPILOGUE_GELU_BIAS:
                epilogue = HIPBLASLT_EPILOGUE_DGELU_BGRAD;
                break;
            case HIPBLASLT_EPILOGUE_RELU:
                epilogue = HIPBLASLT_EPILOGUE_DRELU;
                break;
            case HIPBLASLT_EPILOGUE_RELU_BIAS:
                epilogue = HIPBLASLT_EPILOGUE_DRELU_BGRAD;
                break;
            default:
                break;
            }
            if((epilogue == HIPBLASLT_EPILOGUE_DGELU || epilogue == HIPBLASLT_EPILOGUE_DGELU_BGRAD
                || epilogue == HIPBLASLT_EPILOGUE_DRELU
                || epilogue == HIPBLASLT_EPILOGUE_DRELU_BGRAD)
               && !arguments.use_e)
            {
                throw std::invalid_argument(
                    "Gradient ReLU/GELU matmul requires auxiliary E storage.");
            }
        }

        if(!arguments.use_e)
            return epilogue;
        switch(epilogue)
        {
        case HIPBLASLT_EPILOGUE_RELU:
            return HIPBLASLT_EPILOGUE_RELU_AUX;
        case HIPBLASLT_EPILOGUE_RELU_BIAS:
            return HIPBLASLT_EPILOGUE_RELU_AUX_BIAS;
        case HIPBLASLT_EPILOGUE_GELU:
            return HIPBLASLT_EPILOGUE_GELU_AUX;
        case HIPBLASLT_EPILOGUE_GELU_BIAS:
            return HIPBLASLT_EPILOGUE_GELU_AUX_BIAS;
        case HIPBLASLT_EPILOGUE_SWISH_EXT:
            return HIPBLASLT_EPILOGUE_SWISH_AUX_EXT;
        case HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT:
            return HIPBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT;
        case HIPBLASLT_EPILOGUE_CLAMP_EXT:
            return HIPBLASLT_EPILOGUE_CLAMP_AUX_EXT;
        case HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT:
            return HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT;
        case HIPBLASLT_EPILOGUE_DGELU:
        case HIPBLASLT_EPILOGUE_DGELU_BGRAD:
        case HIPBLASLT_EPILOGUE_DRELU:
        case HIPBLASLT_EPILOGUE_DRELU_BGRAD:
            return epilogue;
        default:
            throw std::invalid_argument("Selected matmul epilogue does not support auxiliary E.");
        }
    }

    MatmulSwizzleParameters matmulSwizzleParameters(hipDataType          dataType,
                                                    hipblasComputeType_t computeType,
                                                    int                  architecture)
    {
        MatmulSwizzleParameters parameters{};
        switch(dataType)
        {
        case HIP_R_32F:
            if(computeType == HIPBLAS_COMPUTE_32F_FAST_TF32)
            {
                parameters.innerBlock  = 8;
                parameters.vectorWidth = 2;
            }
            else
            {
                parameters.innerBlock  = 4;
                parameters.vectorWidth = 1;
            }
            break;
        case HIP_R_64F:
            parameters.innerBlock  = 4;
            parameters.vectorWidth = 1;
            break;
        case HIP_R_16F:
        case HIP_R_16BF:
            parameters.innerBlock  = 16;
            parameters.vectorWidth = 4;
            break;
        case HIP_R_8I:
        case HIP_R_8F_E5M2_FNUZ:
        case HIP_R_8F_E4M3_FNUZ:
        case HIP_R_8F_E4M3:
        case HIP_R_8F_E5M2:
            parameters.innerBlock  = 32;
            parameters.vectorWidth = 8;
            break;
        case HIP_R_4F_E2M1:
            parameters.kBlockMultiple = architecture == 950 ? 1 : 2;
            parameters.innerBlock     = 16;
            parameters.vectorWidth    = 8;
            break;
        case HIP_R_6F_E2M3:
        case HIP_R_6F_E3M2:
            // Sizing only: HIPBLASLT_ORDER_COL256_R128_EXT tiles hold 128 K per row.
            parameters.innerBlock  = 128;
            parameters.vectorWidth = 16;
            break;
        default:
            throw std::runtime_error("Unsupported datatype for matmul swizzling.");
        }

        parameters.packingFactor = 16 / parameters.vectorWidth / realDataTypeSize(dataType);
        return parameters;
    }

    MatmulPreparation
        prepareMatmulProblems(const Arguments&                              arguments,
                              std::span<const MatmulProblem>                matmulProblems,
                              const MatmulDataTypes&                        dataTypes,
                              bool                                          swizzleA,
                              bool                                          swizzleB,
                              hipblaslt::hostnumerics::MxScaleStorageLayout scaleLayoutA,
                              hipblaslt::hostnumerics::MxScaleStorageLayout scaleLayoutB,
                              int                                           architecture)
    {
        MatmulPreparation preparation;
        preparation.problems.resize(matmulProblems.size());

        for(size_t index = 0; index < matmulProblems.size(); ++index)
        {
            const auto& problem         = matmulProblems[index];
            auto&       preparedProblem = preparation.problems[index];

            set_alpha_type(
                preparedProblem.alpha, arguments, dataTypes.computeScalar, problem.a.apiType);
            set_beta_type(
                preparedProblem.beta, arguments, dataTypes.computeScalar, problem.a.apiType);
            if(arguments.scaleAlpha_vector)
                set_compute_type_value_from_double(
                    preparedProblem.alpha, 1.0, dataTypes.computeScalar, problem.a.apiType);

            preparedProblem.a.elements    = problem.a.allocationElements;
            preparedProblem.a.batchStride = problem.a.batchStride();
            if(swizzleA)
            {
                const auto parameters = matmulSwizzleParameters(
                    problem.a.apiType, arguments.compute_type, architecture);
                constexpr int64_t microRows      = 16;
                const int64_t     reductionBlock = parameters.kPaddingElements();
                const int64_t swizzledStride = ((problem.m + microRows - 1) / microRows) * microRows
                                               * ((problem.k + reductionBlock - 1) / reductionBlock)
                                               * reductionBlock;
                if(problem.batchCount > 1 && problem.a.batchStride() != 0)
                {
                    preparedProblem.a.batchStride = swizzledStride;
                    preparedProblem.a.replacedUnsupportedBatchStride
                        = problem.a.batchStride()
                              != problem.a.leadingDimension() * problem.a.columns()
                          && problem.a.batchStride() != swizzledStride;
                }
                preparedProblem.a.elements = problem.batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY
                                                 ? swizzledStride
                                                 : problem.batchCount * swizzledStride;
            }

            preparedProblem.b.elements    = problem.b.allocationElements;
            preparedProblem.b.batchStride = problem.b.batchStride();
            if(swizzleB)
            {
                const auto parameters = matmulSwizzleParameters(
                    problem.b.apiType, arguments.compute_type, architecture);
                constexpr int64_t microColumns   = 16;
                const int64_t     reductionBlock = parameters.kPaddingElements();
                const int64_t     swizzledStride
                    = ((problem.n + microColumns - 1) / microColumns) * microColumns
                      * ((problem.k + reductionBlock - 1) / reductionBlock) * reductionBlock;
                if(problem.batchCount > 1 && problem.b.batchStride() != 0)
                {
                    preparedProblem.b.batchStride = swizzledStride;
                    preparedProblem.b.replacedUnsupportedBatchStride
                        = problem.b.batchStride()
                              != problem.b.leadingDimension() * problem.b.columns()
                          && problem.b.batchStride() != swizzledStride;
                }
                preparedProblem.b.elements = problem.batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY
                                                 ? swizzledStride
                                                 : problem.batchCount * swizzledStride;
            }

            preparedProblem.outputCopyElements
                = arguments.unit_check || arguments.norm_check || arguments.allclose_check
                      ? problem.d.allocationElements
                      : 0;
            preparedProblem.scaleAlphaElements
                = arguments.scaleAlpha_vector ? problem.m : (arguments.device_scalar_alpha ? 1 : 0);

            if(problem.batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                if(arguments.scaleA == hipblaslt_scaling_format::Scalar)
                    preparedProblem.a.scaleElements = 1;
                else if(arguments.scaleA == hipblaslt_scaling_format::Vector)
                    preparedProblem.a.scaleElements = problem.m;
                else if(isW4A16Scaling(arguments.scaleA))
                    preparedProblem.a.scaleElements = w4a16::scaleBytes(
                        problem.m,
                        divideRoundUp(problem.k, w4a16GroupSize(arguments.scaleA)),
                        isW4A16ZeroPoint(arguments.scaleA));
                else if(isBlockScaling(arguments.scaleA))
                {
                    const size_t scaleBlock = blockSize(arguments.scaleA);
                    const size_t blockAxis  = problem.operationA == HIPBLAS_OP_T ? 0 : 1;
                    preparedProblem.a.mxScaleStorage
                        = mxScaleStoragePlan(problem.a, blockAxis, scaleBlock, scaleLayoutA);
                    preparedProblem.a.scaleElements
                        = preparedProblem.a.mxScaleStorage->physicalByteCount();
                }

                if(arguments.scaleB == hipblaslt_scaling_format::Scalar)
                    preparedProblem.b.scaleElements = 1;
                else if(arguments.scaleB == hipblaslt_scaling_format::Vector)
                    preparedProblem.b.scaleElements = problem.n;
                else if(isBlockScaling(arguments.scaleB))
                {
                    const size_t scaleBlock = blockSize(arguments.scaleB);
                    const size_t blockAxis  = problem.operationB == HIPBLAS_OP_N ? 0 : 1;
                    preparedProblem.b.mxScaleStorage
                        = mxScaleStoragePlan(problem.b, blockAxis, scaleBlock, scaleLayoutB);
                    preparedProblem.b.scaleElements
                        = preparedProblem.b.mxScaleStorage->physicalByteCount();
                }

                if(arguments.bias_vector)
                {
                    if(arguments.bias_source == hipblaslt_bias_source::a
                       || arguments.bias_source == hipblaslt_bias_source::d)
                        preparedProblem.biasElements = problem.m;
                    else if(arguments.bias_source == hipblaslt_bias_source::b)
                        preparedProblem.biasElements = problem.n;

                    preparedProblem.biasElements = hipblaslt_bench::rotating_bias_elements(
                        preparedProblem.biasElements, arguments.bias_stride, problem.batchCount);
                }

                preparedProblem.epilogue = matmulEpilogue(arguments);
                preparedProblem.epilogueEnabled
                    = preparedProblem.epilogue != HIPBLASLT_EPILOGUE_DEFAULT
                      || arguments.scaleAlpha_vector || arguments.amaxD;
            }
            else
            {
                if(arguments.scaleA == hipblaslt_scaling_format::Scalar)
                    preparedProblem.a.scaleElements = 1;
                if(arguments.scaleB == hipblaslt_scaling_format::Scalar)
                    preparedProblem.b.scaleElements = 1;
            }

            const auto bytes = [](size_t elements, size_t elementBytes) {
                const auto boundedElements
                    = std::min(elements, static_cast<size_t>(std::numeric_limits<int64_t>::max()));
                return hipblaslt_bench::size_mul(boundedElements, elementBytes);
            };
            const auto scaleBytes = [&](const PreparedMatmulOperand& operand,
                                        hipblaslt_scaling_format     format) {
                return isBlockScaling(format) || isW4A16Scaling(format)
                           ? bytes(operand.scaleElements, problem.batchCount)
                           : bytes(operand.scaleElements, realDataTypeSize(dataTypes.coefficient));
            };
            hipblaslt_bench::RotatingTensors tensors;
            tensors.a = bytes(preparedProblem.a.elements, realDataTypeSize(problem.a.apiType));
            tensors.b = bytes(preparedProblem.b.elements, realDataTypeSize(problem.b.apiType));
            tensors.c = bytes(problem.c.allocationElements, realDataTypeSize(problem.c.apiType));
            tensors.d = bytes(problem.d.allocationElements, realDataTypeSize(problem.d.apiType));
            tensors.e = bytes(problem.auxiliaryAllocationElements(),
                              realDataTypeSize(dataTypes.auxiliary));
            tensors.bias
                = bytes(preparedProblem.biasElements, realDataTypeSize(dataTypes.biasStorage));
            tensors.scale_alpha_vec = bytes(preparedProblem.scaleAlphaElements,
                                            realDataTypeSize(dataTypes.coefficient));
            tensors.scale_a         = scaleBytes(preparedProblem.a, arguments.scaleA);
            tensors.scale_b         = scaleBytes(preparedProblem.b, arguments.scaleB);
            tensors.reads_c
                = compute_type_value_as_double(preparedProblem.beta, dataTypes.computeScalar) != 0;
            tensors.general_batched   = problem.batchMode != HIPBLASLT_BATCH_MODE_STRIDED;
            tensors.num_batches       = problem.batchCount;
            preparation.rotatingBytes = hipblaslt_bench::size_add(
                preparation.rotatingBytes, hipblaslt_bench::rotating_block_bytes(tensors));
        }

        return preparation;
    }
} // namespace hipblaslt::client
