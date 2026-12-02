// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <string>

#include <hip/hip_runtime.h>

#include <hipblaslt/hipblaslt.h>
#include <hipdnn_data_sdk/utilities/ScopedResource.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "HipblasltMatmulPlan.hpp"
#include "HipblasltUtils.hpp"
#include "HipdnnEnginePluginHandle.hpp"

namespace hipblaslt_plugin
{
namespace
{
inline int64_t getBatchCount(const std::vector<int64_t>& dims)
{
    PLUGIN_THROW_IF_TRUE(dims.size() < 2,
                         HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                         "Failed to calculate batch count:expected at least 2 dimensions");
    return std::accumulate(dims.begin(), dims.end() - 2, int64_t{1}, std::multiplies<>());
}

// hipBLASLt flattens all batch dimensions into one count and takes a single batch
// stride. That addresses the same elements as the tensor only when the batch axes nest
// contiguously: each axis with extent above one must stride by the stride of the
// innermost such axis times the extents inside it. An axis of extent one never
// advances, so its stride is ignored. Returns the flattened batch stride, or 0 when
// every batch axis has extent one.
int64_t flattenedBatchStride(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& t)
{
    const auto& dims = t.dims();
    const auto& strides = t.strides();
    const size_t batchRank = dims.size() - 2;

    int64_t flattened = 0;
    int64_t extentInside = 1;
    bool anchored = false;
    for(size_t i = batchRank; i-- > 0;)
    {
        if(dims[i] == 1)
        {
            continue;
        }
        if(!anchored)
        {
            anchored = true;
            flattened = strides[i];
            extentInside = dims[i];
            continue;
        }
        PLUGIN_THROW_IF_TRUE(
            strides[i] != flattened * extentInside,
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Matmul: batch strides of tensor " + t.name()
                + " are not uniform; hipBLASLt supports one flattened batch stride");
        extentInside *= dims[i];
    }
    return flattened;
}

// The bias pointer hipBLASLt gets for the algorithm search, before the real one is
// known at execute time. warmUpCodeLoad() puts it back after its GEMM.
void* dummyBiasPointer()
{
    return reinterpret_cast<void*>(0x1);
}
} // namespace

hipblasOperation_t MatmulParams::getTrans(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& t)
{
    const auto& strides = t.strides();
    PLUGIN_THROW_IF_FALSE(strides.size() > 1,
                          HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                          "Unsupported stride for input matrix: " + t.name());
    // Row-major storage: dims are swapped in layout, no additional transpose
    if(strides[strides.size() - 1] == 1)
    {
        return HIPBLAS_OP_N;
    }
    // Column-major storage: dims not swapped, need transpose
    if(strides[strides.size() - 2] == 1)
    {
        return HIPBLAS_OP_T;
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM, "Unsupported stride for input matrix: " + t.name());
}

hipblasComputeType_t MatmulParams::getComputeDataType(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tA,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tB)
{
    const auto hipDataTypeA = hipblaslt_utils::tensorDataTypeToHipDataType(tA.dataType());
    const auto hipDataTypeB = hipblaslt_utils::tensorDataTypeToHipDataType(tB.dataType());
    if(hipDataTypeA == hipDataTypeB && hipDataTypeA == HIP_R_16F)
    {
        return HIPBLAS_COMPUTE_32F_FAST_16F;
    }
    if(hipDataTypeA == hipDataTypeB && hipDataTypeA == HIP_R_16BF)
    {
        return HIPBLAS_COMPUTE_32F_FAST_16BF;
    }
    return HIPBLAS_COMPUTE_32F;
}

MatmulParams::MatmulParams(
    const hipdnn_flatbuffers_sdk::data_objects::MatmulAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
    : MatmulParams(attributes, nullptr, nullptr, tensorMap)
{
}

MatmulParams::MatmulParams(
    const hipdnn_flatbuffers_sdk::data_objects::MatmulAttributes& attributes,
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* biasAttr,
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* activAttr,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
{
    const auto tA = hipblaslt_utils::findTensorAttributes(tensorMap, attributes.a_tensor_uid());
    const auto tB = hipblaslt_utils::findTensorAttributes(tensorMap, attributes.b_tensor_uid());
    const auto tC = hipblaslt_utils::findTensorAttributes(tensorMap, attributes.c_tensor_uid());

    _matrixLayoutA = HipblasltMatrixLayout(tA);
    _matrixLayoutB = HipblasltMatrixLayout(tB);

    // The plan writes the final output of the fused chain; the matmul output is a virtual
    // intermediate in a fused graph.
    auto tFinal = tC;
    if(activAttr != nullptr)
    {
        tFinal = hipblaslt_utils::findTensorAttributes(tensorMap, activAttr->out_0_tensor_uid());
    }
    else if(biasAttr != nullptr)
    {
        tFinal = hipblaslt_utils::findTensorAttributes(tensorMap, biasAttr->out_0_tensor_uid());
    }
    _matrixLayoutC = HipblasltMatrixLayout(tFinal);

    const auto& aDims = tA.dims();
    const auto& bDims = tB.dims();
    const auto& cDims = tC.dims();
    if(aDims.size() != bDims.size() || aDims.size() != cDims.size())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported input matrix ranks: they should be the same");
    }

    hipDataType biasDataType = HIP_R_32F;
    if(biasAttr != nullptr)
    {
        if(!biasAttr->in_1_tensor_uid().has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "MatmulParams: biasAttr missing in_1_tensor_uid");
        }

        if(biasAttr->in_0_tensor_uid() == attributes.c_tensor_uid())
        {
            _biasUid = biasAttr->in_1_tensor_uid();
        }
        else if(biasAttr->in_1_tensor_uid().value() == attributes.c_tensor_uid())
        {
            _biasUid = biasAttr->in_0_tensor_uid();
        }
        else
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "MatmulParams: biasAttr tensor UIDs do not match c_tensor_uid");
        }

        const auto tBias = hipblaslt_utils::findTensorAttributes(tensorMap, _biasUid.value());
        const auto& biasDims = tBias.dims();

        PLUGIN_THROW_IF_TRUE(
            biasDims.empty() || biasDims.back() != cDims.back()
                || std::accumulate(
                       biasDims.cbegin(), biasDims.cend(), int64_t(1), std::multiplies<>())
                       != biasDims.back(),
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Bias tensor dims must be equal to column dimension of output matrix");
        biasDataType = hipblaslt_utils::tensorDataTypeToHipDataType(tBias.dataType());
    }

    // Row-major BLAS trick: to compute C = A * B with row-major data,
    // we compute C^T = B^T * A^T with column-major BLAS.
    // So we swap the transpose operations: transA in desc = getTrans(B), transB in desc = getTrans(A)
    _matmulDesc
        = HipblasltMatmulDesc(getTrans(tB), getTrans(tA), getComputeDataType(tA, tB), HIP_R_32F);
    setEpilogue(activAttr, biasDataType);

    if(aDims.size() > 2)
    {
        setBatchInfo(tA, tB, tC, tFinal);
    }
}

void MatmulParams::setBatchInfo(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tA,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tB,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tC,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tFinal)
{
    // Batch support: we flatten all batch dimensions (all except last two) into a single batch count.
    // hipBLASLt uses a single strided batch offset, so we can only support uniform batch strides;
    // batch axes of extent 1 are ignored.
    // Supported: [3, M, K] x [1, K, N] or [3, M, K] x [3, K, N] - single batch dimension, uniform stride.
    // Not supported: [3, 1, M, K] x [1, 3, K, N] - would require non-uniform stride pattern for broadcasting.
    const int64_t aBatch = getBatchCount(tA.dims());
    const int64_t bBatch = getBatchCount(tB.dims());
    const auto cDims = tC.dims();
    const int64_t cBatch = getBatchCount(cDims);

    if(aBatch != bBatch && aBatch != 1 && bBatch != 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported input matrix batch dimensions: they should be equal or one of them "
            "should be 1");
    }

    if(cBatch != std::max(aBatch, bBatch))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported matrix batch dimensions: output batch should be the same as the max "
            "of the input batch dimensions");
    }

    if(cBatch > 1)
    {
        // The layout takes its batch count from the matmul output tensor and its offset and
        // strides from the final output, so the two must agree on the batch dimensions and
        // the flattened batch stride.
        const auto finalDims = tFinal.dims();
        PLUGIN_THROW_IF_TRUE(finalDims.size() != cDims.size()
                                 || !std::equal(cDims.begin(), cDims.end() - 2, finalDims.begin()),
                             HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                             "Matmul: final output batch dimensions must equal the matmul output "
                             "batch dimensions");
        const int64_t finalBatchStride = flattenedBatchStride(tFinal);
        PLUGIN_THROW_IF_TRUE(finalBatchStride != flattenedBatchStride(tC),
                             HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                             "Matmul: final output batch stride must equal the matmul output "
                             "batch stride");

        _matrixLayoutA.setBatchCount(cBatch);
        _matrixLayoutB.setBatchCount(cBatch);
        _matrixLayoutC.setBatchCount(cBatch);

        if(aBatch > 1)
        {
            _matrixLayoutA.setStridedBatchOffset(flattenedBatchStride(tA));
        }
        if(bBatch > 1)
        {
            _matrixLayoutB.setStridedBatchOffset(flattenedBatchStride(tB));
        }
        _matrixLayoutC.setStridedBatchOffset(finalBatchStride);
    }
}

void MatmulParams::setEpilogue(
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* activAttr,
    hipDataType biasDataType)
{
    const auto epilogueParams
        = hipblaslt_utils::mapPointwiseModeToHipblasLtEpilogue(activAttr, _biasUid.has_value());

    THROW_ON_HIPBLASLT_FAILURE(hipblasLtMatmulDescSetAttribute(_matmulDesc.matmulDesc(),
                                                               HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                                               &epilogueParams.epilogue,
                                                               sizeof(epilogueParams.epilogue)));
    if(epilogueParams.act0 != 0.0f)
    {
        THROW_ON_HIPBLASLT_FAILURE(
            hipblasLtMatmulDescSetAttribute(_matmulDesc.matmulDesc(),
                                            HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT,
                                            &epilogueParams.act0,
                                            sizeof(epilogueParams.act0)));
    }
    if(epilogueParams.act1 != 0.0f)
    {
        THROW_ON_HIPBLASLT_FAILURE(
            hipblasLtMatmulDescSetAttribute(_matmulDesc.matmulDesc(),
                                            HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT,
                                            &epilogueParams.act1,
                                            sizeof(epilogueParams.act1)));
    }

    if(_biasUid.has_value())
    {
        THROW_ON_HIPBLASLT_FAILURE(
            hipblasLtMatmulDescSetAttribute(_matmulDesc.matmulDesc(),
                                            HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                            &biasDataType,
                                            sizeof(biasDataType)));

        // hipBLASLt requires initialized bias pointer in matmul descriptor for algorithm search.
        // Since the pointer is unknown on this stage, we initialize it by dummy pointer to update it in execution stage.
        void* dummyBiasPtr = dummyBiasPointer();
        THROW_ON_HIPBLASLT_FAILURE(
            hipblasLtMatmulDescSetAttribute(_matmulDesc.matmulDesc(),
                                            HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                            static_cast<const void*>(&dummyBiasPtr),
                                            sizeof(dummyBiasPtr)));
    }
}

const HipblasltMatrixLayout& MatmulParams::a() const
{
    return _matrixLayoutA;
}

const HipblasltMatrixLayout& MatmulParams::b() const
{
    return _matrixLayoutB;
}

const HipblasltMatrixLayout& MatmulParams::c() const
{
    return _matrixLayoutC;
}

const HipblasltMatmulDesc& MatmulParams::desc() const
{
    return _matmulDesc;
}

const std::optional<int64_t>& MatmulParams::biasUid() const
{
    return _biasUid;
}

MatmulPlan::MatmulPlan(const HipdnnEnginePluginHandle& handle, MatmulParams&& params)
    : _params(std::move(params))
{
    // hipBLASLt requests the max workspace size for the search algorithm
    // so that it fits within the available memory size.
    // So for better performance we set 128 MB here since
    // it is enough to get the most performant solution from hipblaslt.
    auto maxWorkspaceSize = static_cast<size_t>(128 * 1024 * 1024); // 128MB
    hipblasLtMatmulPreference_t prefHandle;
    THROW_ON_HIPBLASLT_FAILURE(hipblasLtMatmulPreferenceCreate(&prefHandle));
    // Own the preference via RAII.
    const hipdnn_data_sdk::utilities::ScopedResource<hipblasLtMatmulPreference_t> pref(
        prefHandle, [](hipblasLtMatmulPreference_t p) {
            LOG_ON_HIPBLASLT_FAILURE(hipblasLtMatmulPreferenceDestroy(p));
        });

    THROW_ON_HIPBLASLT_FAILURE(
        hipblasLtMatmulPreferenceSetAttribute(pref.get(),
                                              HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &maxWorkspaceSize,
                                              sizeof(maxWorkspaceSize)));

    // Row-major BLAS trick: swap A and B layouts
    constexpr int REQUEST_SOLUTIONS = 1;
    std::array<hipblasLtMatmulHeuristicResult_t, REQUEST_SOLUTIONS> heuristicResult{};
    int returnedAlgoCount = 0;
    THROW_ON_HIPBLASLT_FAILURE(hipblasLtMatmulAlgoGetHeuristic(handle.hipblasltHandle,
                                                               _params.desc().matmulDesc(),
                                                               _params.b().matrixLayout(),
                                                               _params.a().matrixLayout(),
                                                               _params.c().matrixLayout(),
                                                               _params.c().matrixLayout(),
                                                               pref.get(),
                                                               REQUEST_SOLUTIONS,
                                                               heuristicResult.data(),
                                                               &returnedAlgoCount));

    PLUGIN_THROW_IF_FALSE(returnedAlgoCount > 0,
                          HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                          "hipBLASLt has not found algorithm!");

    _heuristicResult = heuristicResult[0];
    _workspaceSize = _heuristicResult.workspaceSize;
}

namespace
{

std::optional<size_t> checkedMul(size_t a, size_t b)
{
    if(a != 0 && b > std::numeric_limits<size_t>::max() / a)
    {
        return std::nullopt;
    }
    return a * b;
}

std::optional<size_t> checkedAdd(size_t a, size_t b)
{
    if(b > std::numeric_limits<size_t>::max() - a)
    {
        return std::nullopt;
    }
    return a + b;
}

} // namespace

std::optional<size_t> addressedElementCount(
    uint64_t rows, uint64_t cols, int64_t ld, int64_t batchCount, int64_t batchStride)
{
    if(ld < 0 || batchStride < 0)
    {
        return std::nullopt;
    }
    if(rows == 0 || cols == 0)
    {
        return size_t{0};
    }

    // The last column starts at (cols - 1) * ld and holds rows elements; a padded ld
    // reserves ld * cols. A short or zero ld makes the columns overlap, so there the
    // end of the last column is the larger term and the exact one.
    const auto lastColumnStart = checkedMul(static_cast<size_t>(cols - 1), static_cast<size_t>(ld));
    const auto paddedColumns = checkedMul(static_cast<size_t>(ld), static_cast<size_t>(cols));
    if(!lastColumnStart.has_value() || !paddedColumns.has_value())
    {
        return std::nullopt;
    }
    const auto lastColumnEnd = checkedAdd(*lastColumnStart, static_cast<size_t>(rows));
    if(!lastColumnEnd.has_value())
    {
        return std::nullopt;
    }
    const auto perMatrix = std::max(*lastColumnEnd, *paddedColumns);
    if(batchCount <= 1)
    {
        return perMatrix;
    }

    const auto lastBatchStart
        = checkedMul(static_cast<size_t>(batchCount - 1), static_cast<size_t>(batchStride));
    if(!lastBatchStart.has_value())
    {
        return std::nullopt;
    }
    return checkedAdd(*lastBatchStart, perMatrix);
}

namespace
{

// Only the types dnn-providers/hipblaslt-provider/docs/OperationSupport.md lists for
// Matmul: FP32/FP16/BF16 operands, FP32 or the output type for bias. Throws rather
// than guess on anything else -- an unhandled type must not silently undersize a
// scratch buffer.
size_t hipDataTypeByteSize(hipDataType type)
{
    switch(type)
    {
    case HIP_R_32F:
        return 4;
    case HIP_R_16F:
    case HIP_R_16BF:
        return 2;
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "warmUpCodeLoad: unhandled hipDataType " + std::to_string(static_cast<int>(type)));
    }
}

template <typename T>
T matrixLayoutAttribute(hipblasLtMatrixLayout_t layout, hipblasLtMatrixLayoutAttribute_t attr)
{
    T value{};
    size_t written = 0;
    THROW_ON_HIPBLASLT_FAILURE(
        hipblasLtMatrixLayoutGetAttribute(layout, attr, &value, sizeof(value), &written));
    return value;
}

// Bytes of the elements hipblasLtMatmul can address in the layout, or std::nullopt when
// the count does not fit in size_t.
std::optional<size_t> layoutByteSize(hipblasLtMatrixLayout_t layout)
{
    const auto rows = matrixLayoutAttribute<uint64_t>(layout, HIPBLASLT_MATRIX_LAYOUT_ROWS);
    const auto cols = matrixLayoutAttribute<uint64_t>(layout, HIPBLASLT_MATRIX_LAYOUT_COLS);
    const auto ld = matrixLayoutAttribute<int64_t>(layout, HIPBLASLT_MATRIX_LAYOUT_LD);
    const auto batchCount
        = matrixLayoutAttribute<int32_t>(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT);
    const auto batchStride
        = matrixLayoutAttribute<int64_t>(layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET);
    const auto type = matrixLayoutAttribute<uint32_t>(layout, HIPBLASLT_MATRIX_LAYOUT_TYPE);

    const auto elements = addressedElementCount(rows, cols, ld, batchCount, batchStride);
    if(!elements.has_value())
    {
        return std::nullopt;
    }
    return checkedMul(*elements, hipDataTypeByteSize(static_cast<hipDataType>(type)));
}

// hipMalloc()s a scratch device buffer of `bytes` (or stays empty for 0) and
// hipFree()s it on destruction or on a throw while constructing a sibling buffer, so
// warmUpCodeLoad() never leaks device memory on an early exit.
class ScratchDeviceBuffer
{
public:
    explicit ScratchDeviceBuffer(size_t bytes)
    {
        if(bytes == 0)
        {
            return;
        }
        if(const auto status = hipMalloc(&_ptr, bytes); status != hipSuccess)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "warmUpCodeLoad: hipMalloc(" + std::to_string(bytes)
                    + ") failed: " + std::string(hipGetErrorString(status)));
        }
    }
    ~ScratchDeviceBuffer()
    {
        if(_ptr != nullptr)
        {
            static_cast<void>(hipFree(_ptr));
        }
    }
    ScratchDeviceBuffer(const ScratchDeviceBuffer&) = delete;
    ScratchDeviceBuffer& operator=(const ScratchDeviceBuffer&) = delete;
    ScratchDeviceBuffer(ScratchDeviceBuffer&&) = delete;
    ScratchDeviceBuffer& operator=(ScratchDeviceBuffer&&) = delete;

    void* ptr() const
    {
        return _ptr;
    }

private:
    void* _ptr = nullptr;
};

// Puts the plan's dummy bias pointer back on the descriptor when it goes out of scope,
// so the descriptor never keeps a pointer to a scratch bias buffer that is freed.
class BiasPointerReset
{
public:
    explicit BiasPointerReset(hipblasLtMatmulDesc_t desc)
        : _desc(desc)
    {
    }
    ~BiasPointerReset()
    {
        void* dummyPtr = dummyBiasPointer();
        LOG_ON_HIPBLASLT_FAILURE(
            hipblasLtMatmulDescSetAttribute(_desc,
                                            HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                            static_cast<const void*>(&dummyPtr),
                                            sizeof(dummyPtr)));
    }
    BiasPointerReset(const BiasPointerReset&) = delete;
    BiasPointerReset& operator=(const BiasPointerReset&) = delete;
    BiasPointerReset(BiasPointerReset&&) = delete;
    BiasPointerReset& operator=(BiasPointerReset&&) = delete;

private:
    hipblasLtMatmulDesc_t _desc;
};

} // namespace

void MatmulPlan::warmUpCodeLoad(const HipdnnEnginePluginHandle& handle) const
{
    try
    {
        const auto aBytes = layoutByteSize(_params.a().matrixLayout());
        const auto bBytes = layoutByteSize(_params.b().matrixLayout());
        const auto cBytes = layoutByteSize(_params.c().matrixLayout());
        // hipblasLtMatmul takes a null operand pointer as an error, so an operand with
        // no addressable element, or one whose size does not fit, skips the warm-up.
        if(!aBytes.has_value() || !bBytes.has_value() || !cBytes.has_value() || *aBytes == 0
           || *bBytes == 0 || *cBytes == 0)
        {
            HIPDNN_PLUGIN_LOG_INFO("warmUpCodeLoad skipped: an operand has no addressable size");
            return;
        }

        const ScratchDeviceBuffer aBuf(*aBytes);
        const ScratchDeviceBuffer bBuf(*bBytes);
        // BETA is 0, so C's prior content is never read for anything this result keeps:
        // scratch, uninitialized memory in is as good as zero for a run whose output is
        // discarded.
        const ScratchDeviceBuffer cBuf(*cBytes);
        const ScratchDeviceBuffer workspaceBuf(_workspaceSize);

        // The bias pointer the heuristic search set is a dummy: a real matmul call
        // dereferences it, so it needs a real buffer here, sized to the output's row
        // count (already the validated bias length) and the bias data type the
        // epilogue already recorded on the descriptor. The plan's descriptor gets the
        // dummy back before the scratch buffer frees.
        std::optional<ScratchDeviceBuffer> biasBuf;
        std::optional<BiasPointerReset> biasPointerReset;
        if(_params.biasUid().has_value())
        {
            uint32_t biasTypeRaw = 0;
            size_t written = 0;
            THROW_ON_HIPBLASLT_FAILURE(
                hipblasLtMatmulDescGetAttribute(_params.desc().matmulDesc(),
                                                HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                &biasTypeRaw,
                                                sizeof(biasTypeRaw),
                                                &written));
            const auto rows = matrixLayoutAttribute<uint64_t>(_params.c().matrixLayout(),
                                                              HIPBLASLT_MATRIX_LAYOUT_ROWS);
            const auto biasBytes
                = checkedMul(static_cast<size_t>(rows),
                             hipDataTypeByteSize(static_cast<hipDataType>(biasTypeRaw)));
            if(!biasBytes.has_value() || *biasBytes == 0)
            {
                HIPDNN_PLUGIN_LOG_INFO("warmUpCodeLoad skipped: the bias has no addressable size");
                return;
            }
            biasBuf.emplace(*biasBytes);
            biasPointerReset.emplace(_params.desc().matmulDesc());
            void* biasPtr = biasBuf->ptr();
            THROW_ON_HIPBLASLT_FAILURE(
                hipblasLtMatmulDescSetAttribute(_params.desc().matmulDesc(),
                                                HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                static_cast<const void*>(&biasPtr),
                                                sizeof(biasPtr)));
        }

        THROW_ON_HIPBLASLT_FAILURE(hipblasLtMatmul(handle.hipblasltHandle,
                                                   _params.desc().matmulDesc(),
                                                   &ALPHA,
                                                   bBuf.ptr(),
                                                   _params.b().matrixLayout(),
                                                   aBuf.ptr(),
                                                   _params.a().matrixLayout(),
                                                   &BETA,
                                                   cBuf.ptr(),
                                                   _params.c().matrixLayout(),
                                                   cBuf.ptr(),
                                                   _params.c().matrixLayout(),
                                                   &_heuristicResult.algo,
                                                   workspaceBuf.ptr(),
                                                   _workspaceSize,
                                                   handle.getStream()));

        // The scratch buffers are about to free; the matmul above must have finished
        // using them first. hipBLASLt loads a code object only when a GEMM launches, so
        // this warm-up is what makes a plan build allocate scratch and synchronize the
        // device: a plan build on another thread can invalidate a Global-mode stream
        // capture. The cost is one GEMM on the operand footprint, and a failure of any
        // step is logged below and never fails the build.
        if(const auto status = hipStreamSynchronize(handle.getStream()); status != hipSuccess)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "warmUpCodeLoad: hipStreamSynchronize failed: "
                    + std::string(hipGetErrorString(status)));
        }
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_WARN(
            "warmUpCodeLoad failed, the code object loads on the first execute: " << e.what());
    }
    catch(...)
    {
        HIPDNN_PLUGIN_LOG_WARN("warmUpCodeLoad failed, the code object loads on the first execute");
    }
}

size_t MatmulPlan::getWorkspaceSize([[maybe_unused]] const HipdnnEnginePluginHandle& handle) const
{
    return _workspaceSize;
}

void MatmulPlan::execute(const HipdnnEnginePluginHandle& handle,
                         const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                         uint32_t numDeviceBuffers,
                         void* workspace) const
{
    const auto aBuffer
        = hipblaslt_utils::findDeviceBuffer(_params.a().uid(), deviceBuffers, numDeviceBuffers);
    const auto bBuffer
        = hipblaslt_utils::findDeviceBuffer(_params.b().uid(), deviceBuffers, numDeviceBuffers);
    const auto cBuffer
        = hipblaslt_utils::findDeviceBuffer(_params.c().uid(), deviceBuffers, numDeviceBuffers);

    // Update bias pointer in the descriptor if they are present.
    if(_params.biasUid().has_value())
    {
        const auto biasBuffer = hipblaslt_utils::findDeviceBuffer(
            _params.biasUid().value(), deviceBuffers, numDeviceBuffers);
        THROW_ON_HIPBLASLT_FAILURE(
            hipblasLtMatmulDescSetAttribute(_params.desc().matmulDesc(),
                                            HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                            static_cast<const void*>(&biasBuffer.ptr),
                                            sizeof(biasBuffer.ptr)));
    }
    // A, B and C matrices are row-major. But hipBLASLt works with column-major matrices
    // To work with row-major matrices, we transpose them.
    // This is done by changing the order of A and B matrices in arguments:
    //  C = A * B => C^T = (A * B)^T => C^T = B^T * A^T
    // Due to this formula, we changed the order of A and B matrices in arguments
    THROW_ON_HIPBLASLT_FAILURE(hipblasLtMatmul(handle.hipblasltHandle,
                                               _params.desc().matmulDesc(),
                                               &ALPHA,
                                               bBuffer.ptr,
                                               _params.b().matrixLayout(),
                                               aBuffer.ptr,
                                               _params.a().matrixLayout(),
                                               &BETA,
                                               cBuffer.ptr,
                                               _params.c().matrixLayout(),
                                               cBuffer.ptr,
                                               _params.c().matrixLayout(),
                                               &_heuristicResult.algo,
                                               workspace,
                                               _workspaceSize,
                                               handle.getStream()));
}

} // namespace hipblaslt_plugin
