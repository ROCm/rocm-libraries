// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Every public enum in hipBLASLt's headers, plus HIP's hipDataType and hipBLAS's common enums.
// Bind each value with one ENUM_VALUE(e, <C value>) line. Its Python name is the C name without
// the enum's prefix, and it's recorded in the registry tests/test_enums.py compares with the
// headers. Values left out on purpose are in ALLOWED_MISSING in src/hipblaslt/_coverage.py.
#include "init.hpp"

#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;

namespace
{
    // C enum name -> C value name -> (Python enum name, Python value name, integer value).
    using Registry
        = std::map<std::string,
                   std::map<std::string, std::tuple<std::string, std::string, long long>>>;

    Registry& registry()
    {
        static Registry r;
        return r;
    }

    // A C enum bound as a Python IntEnum.
    template <typename E>
    class Enum
    {
    public:
        // A value's Python name is its C name without the first of `prefixes` it starts with.
        Enum(nb::module_&                       m,
             const char*                        py_enum,
             const char*                        c_enum,
             std::initializer_list<const char*> prefixes)
            : e_(m, py_enum, nb::is_arithmetic())
            , py_enum_(py_enum)
            , c_enum_(c_enum)
            , prefixes_(prefixes)
        {
        }

        // `c_name` is the value's C spelling. A scoped value is spelled with its scope, which
        // isn't part of either name.
        void value(E value, const char* c_name)
        {
            if(const char* scope = std::strrchr(c_name, ':'))
                c_name = scope + 1;
            for(const char* prefix : prefixes_)
            {
                const size_t n = std::strlen(prefix);
                if(std::strncmp(c_name, prefix, n) == 0)
                {
                    e_.value(c_name + n, value);
                    registry()[c_enum_][c_name]
                        = {py_enum_, c_name + n, static_cast<long long>(value)};
                    return;
                }
            }
            throw std::logic_error(std::string(c_name) + " has none of " + c_enum_ + "'s prefixes");
        }

    private:
        nb::enum_<E>             e_;
        const char*              py_enum_;
        const char*              c_enum_;
        std::vector<const char*> prefixes_;
    };
} // namespace

#define ENUM_VALUE(binding, c_value) (binding).value(c_value, #c_value)

void init_enums(nb::module_& m)
{
    {
        Enum<hipDataType> e(m, "DataType", "hipDataType", {"HIP_"});
        ENUM_VALUE(e, HIP_R_32F);
        ENUM_VALUE(e, HIP_R_64F);
        ENUM_VALUE(e, HIP_R_16F);
        ENUM_VALUE(e, HIP_R_8I);
        ENUM_VALUE(e, HIP_R_32I);
        ENUM_VALUE(e, HIP_R_16BF);
        ENUM_VALUE(e, HIP_R_4I);
        ENUM_VALUE(e, HIP_R_8F_E4M3);
        ENUM_VALUE(e, HIP_R_8F_E5M2);
        ENUM_VALUE(e, HIP_R_6F_E2M3);
        ENUM_VALUE(e, HIP_R_6F_E3M2);
        ENUM_VALUE(e, HIP_R_4F_E2M1);
        ENUM_VALUE(e, HIP_R_8F_E4M3_FNUZ);
        ENUM_VALUE(e, HIP_R_8F_E5M2_FNUZ);
    }
    {
        Enum<hipblasComputeType_t> e(m, "ComputeType", "hipblasComputeType_t", {"HIPBLAS_"});
        ENUM_VALUE(e, HIPBLAS_COMPUTE_16F);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_32F);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_32F_FAST_16F);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_32F_FAST_16BF);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_32F_FAST_TF32);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_64F);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_32I);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT);
        ENUM_VALUE(e, HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT);
    }
    {
        Enum<hipblasOperation_t> e(m, "Operation", "hipblasOperation_t", {"HIPBLAS_OP_"});
        ENUM_VALUE(e, HIPBLAS_OP_N);
        ENUM_VALUE(e, HIPBLAS_OP_T);
        ENUM_VALUE(e, HIPBLAS_OP_C);
    }
    {
        Enum<hipblasStatus_t> e(m, "Status", "hipblasStatus_t", {"HIPBLAS_STATUS_"});
        ENUM_VALUE(e, HIPBLAS_STATUS_SUCCESS);
        ENUM_VALUE(e, HIPBLAS_STATUS_NOT_INITIALIZED);
        ENUM_VALUE(e, HIPBLAS_STATUS_ALLOC_FAILED);
        ENUM_VALUE(e, HIPBLAS_STATUS_INVALID_VALUE);
        ENUM_VALUE(e, HIPBLAS_STATUS_MAPPING_ERROR);
        ENUM_VALUE(e, HIPBLAS_STATUS_EXECUTION_FAILED);
        ENUM_VALUE(e, HIPBLAS_STATUS_INTERNAL_ERROR);
        ENUM_VALUE(e, HIPBLAS_STATUS_NOT_SUPPORTED);
        ENUM_VALUE(e, HIPBLAS_STATUS_ARCH_MISMATCH);
        ENUM_VALUE(e, HIPBLAS_STATUS_HANDLE_IS_NULLPTR);
        ENUM_VALUE(e, HIPBLAS_STATUS_INVALID_ENUM);
        ENUM_VALUE(e, HIPBLAS_STATUS_UNKNOWN);
    }
    {
        Enum<hipblasLtEpilogue_t> e(m, "Epilogue", "hipblasLtEpilogue_t", {"HIPBLASLT_EPILOGUE_"});
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_DEFAULT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_RELU);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_BIAS);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_RELU_BIAS);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_GELU);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_GELU_BIAS);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_RELU_AUX);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_RELU_AUX_BIAS);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_DRELU);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_DRELU_BGRAD);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_GELU_AUX);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_GELU_AUX_BIAS);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_DGELU);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_DGELU_BGRAD);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_BGRADA);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_BGRADB);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_SIGMOID);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_SWISH_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_SWISH_AUX_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_CLAMP_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_CLAMP_AUX_EXT);
        ENUM_VALUE(e, HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT);
    }
    {
        Enum<hipblasLtMatmulDescAttributes_t> e(
            m, "MatmulDescAttr", "hipblasLtMatmulDescAttributes_t", {"HIPBLASLT_MATMUL_DESC_"});
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_TRANSA);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_TRANSB);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_BIAS_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_POINTER_MODE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT);
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE);
#endif
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR);
    }
    {
        Enum<hipblasLtMatrixLayoutAttribute_t> e(m,
                                                 "MatrixLayoutAttr",
                                                 "hipblasLtMatrixLayoutAttribute_t",
                                                 {"HIPBLASLT_MATRIX_LAYOUT_", "HIPBLASLT_"});
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_TYPE);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_ORDER);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_ROWS);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_COLS);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_LD);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_LAYOUT_OFFSET);
        ENUM_VALUE(e, HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY);
        ENUM_VALUE(e, HIPBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY);
        ENUM_VALUE(e, HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY);
        ENUM_VALUE(e, HIPBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH);
        ENUM_VALUE(e, HIPBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH);
    }
    {
        Enum<hipblasLtMatmulPreferenceAttributes_t> e(m,
                                                      "PreferenceAttr",
                                                      "hipblasLtMatmulPreferenceAttributes_t",
                                                      {"HIPBLASLT_MATMUL_PREF_"});
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_SEARCH_MODE);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT);
    }
    {
        Enum<hipblasLtMatmulMatrixScale_t> e(
            m, "ScaleMode", "hipblasLtMatmulMatrixScale_t", {"HIPBLASLT_MATMUL_MATRIX_SCALE_"});
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_ZP_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_ZP_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_ZP_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_ZP_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
        ENUM_VALUE(e, HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT);
    }
    {
        Enum<hipblasLtEmulationDescAttributes_t> e(m,
                                                   "EmulationDescAttr",
                                                   "hipblasLtEmulationDescAttributes_t",
                                                   {"HIPBLASLT_EMULATION_DESC_"});
        ENUM_VALUE(e, HIPBLASLT_EMULATION_DESC_STRATEGY);
        ENUM_VALUE(e, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT);
        ENUM_VALUE(e, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL);
        ENUM_VALUE(e, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT);
        ENUM_VALUE(e, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET);
        ENUM_VALUE(e, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER);
    }
    {
        Enum<hipblasLtPointerMode_t> e(
            m, "PointerMode", "hipblasLtPointerMode_t", {"HIPBLASLT_POINTER_MODE_"});
        ENUM_VALUE(e, HIPBLASLT_POINTER_MODE_HOST);
        ENUM_VALUE(e, HIPBLASLT_POINTER_MODE_DEVICE);
        ENUM_VALUE(e, HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST);
        ENUM_VALUE(e, HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT);
    }
    {
        Enum<hipblasLtOrder_t> e(m, "Order", "hipblasLtOrder_t", {"HIPBLASLT_ORDER_"});
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL);
        ENUM_VALUE(e, HIPBLASLT_ORDER_ROW);
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL16_4R32);
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL16_4R16);
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL16_4R8);
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL16_4R4);
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL16_4R2);
        ENUM_VALUE(e, HIPBLASLT_ORDER_COL256_R128_EXT);
    }
    {
        Enum<hipblasLtBatchMode_t> e(
            m, "BatchMode", "hipblasLtBatchMode_t", {"HIPBLASLT_BATCH_MODE_"});
        ENUM_VALUE(e, HIPBLASLT_BATCH_MODE_STRIDED);
        ENUM_VALUE(e, HIPBLASLT_BATCH_MODE_POINTER_ARRAY);
        ENUM_VALUE(e, HIPBLASLT_BATCH_MODE_GROUPED);
    }
    {
        Enum<hipblasLtIntegerWidth_t> e(
            m, "IntegerWidth", "hipblasLtIntegerWidth_t", {"HIPBLASLT_"});
        ENUM_VALUE(e, HIPBLASLT_INTEGER_WIDTH_32);
        ENUM_VALUE(e, HIPBLASLT_INTEGER_WIDTH_64);
    }
    {
        Enum<hipblasLtInt4Encoding_t> e(
            m, "Int4Encoding", "hipblasLtInt4Encoding_t", {"HIPBLASLT_INT4_ENCODING_"});
        ENUM_VALUE(e, HIPBLASLT_INT4_ENCODING_SIGNED_EXT);
        ENUM_VALUE(e, HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT);
    }
    {
        Enum<hipblasLtStreamKTileSchedulingMode_t> e(m,
                                                     "StreamKTileSchedulingMode",
                                                     "hipblasLtStreamKTileSchedulingMode_t",
                                                     {"HIPBLASLT_STREAMK_TILE_SCHEDULING_"});
        ENUM_VALUE(e, HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);
        ENUM_VALUE(e, HIPBLASLT_STREAMK_TILE_SCHEDULING_ON);
        ENUM_VALUE(e, HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO);
    }
    {
        Enum<hipblasLtMatrixTransformDescAttributes_t> e(m,
                                                         "MatrixTransformDescAttr",
                                                         "hipblasLtMatrixTransformDescAttributes_t",
                                                         {"HIPBLASLT_MATRIX_TRANSFORM_DESC_"});
        ENUM_VALUE(e, HIPBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA);
        ENUM_VALUE(e, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB);
    }
    {
        Enum<hipblaslt_ext::GemmType> e(m, "GemmType", "GemmType", {"HIPBLASLT_"});
        ENUM_VALUE(e, hipblaslt_ext::GemmType::HIPBLASLT_GEMM);
        ENUM_VALUE(e, hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM);
    }
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
    {
        Enum<hipblasLtFuseableEpilogue_t> e(
            m, "FuseableEpilogue", "hipblasLtFuseableEpilogue_t", {"HIPBLASLT_FUSEABLE_EPILOGUE_"});
        ENUM_VALUE(e, HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX);
    }
#endif
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
    {
        Enum<hipblasLtFuseablePrologue_t> e(
            m, "FuseablePrologue", "hipblasLtFuseablePrologue_t", {"HIPBLASLT_FUSEABLE_PROLOGUE_"});
        ENUM_VALUE(e, HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX);
    }
#endif
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
    {
        Enum<hipblasLtFusionAttribute_t> e(
            m, "FusionAttr", "hipblasLtFusionAttribute_t", {"HIPBLASLT_FUSION_"});
        ENUM_VALUE(e, HIPBLASLT_FUSION_A2A_SDMA_QUEUES);
        ENUM_VALUE(e, HIPBLASLT_FUSION_A2A_RECV_PTRS);
        ENUM_VALUE(e, HIPBLASLT_FUSION_A2A_EXTENT);
        ENUM_VALUE(e, HIPBLASLT_FUSION_A2A_COMPLETION_MODE);
        ENUM_VALUE(e, HIPBLASLT_FUSION_COMM_CHANNEL);
        ENUM_VALUE(e, HIPBLASLT_FUSION_A2A_PEER_B_PTRS);
        ENUM_VALUE(e, HIPBLASLT_FUSION_A2A_GATHER_BUFFER);
    }
#endif
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
    {
        Enum<hipblasLtA2ACompletionMode_t> e(
            m, "A2ACompletionMode", "hipblasLtA2ACompletionMode_t", {"HIPBLASLT_A2A_COMPLETION_"});
        ENUM_VALUE(e, HIPBLASLT_A2A_COMPLETION_IN_KERNEL_FULL);
    }
#endif

    m.def(
        "_enum_registry",
        []() { return registry(); },
        "{C enum: {C value: (Python enum, Python value, integer)}} for every bound value.");
}
