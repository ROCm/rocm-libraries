// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include <hipblaslt/hipblaslt.h>
#include <hipdnn_flatbuffers_sdk/data_objects/matmul_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

#include "HipblasltMatmulDesc.hpp"
#include "HipblasltMatrixLayout.hpp"
#include "PlanInterface.hpp"

namespace hipblaslt_plugin
{
class MatmulParams
{
public:
    MatmulParams(
        const hipdnn_flatbuffers_sdk::data_objects::MatmulAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap);
    MatmulParams(
        const hipdnn_flatbuffers_sdk::data_objects::MatmulAttributes& attributes,
        const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* biasAttr,
        const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* activAttr,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap);

    MatmulParams(const MatmulParams&) = delete;
    MatmulParams& operator=(const MatmulParams&) = delete;

    MatmulParams(MatmulParams&&) = default;
    MatmulParams& operator=(MatmulParams&&) = default;

    const HipblasltMatrixLayout& a() const;
    const HipblasltMatrixLayout& b() const;
    const HipblasltMatrixLayout& c() const;

    const HipblasltMatmulDesc& desc() const;
    const std::optional<int64_t>& biasUid() const;

private:
    static hipblasOperation_t
        getTrans(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& t);
    static hipblasComputeType_t getComputeDataType(
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tA,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tB);

    void setBatchInfo(
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tA,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tB,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tC,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tFinal);

    void setEpilogue(const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* activAttr,
                     hipDataType biasDataType);

    HipblasltMatmulDesc _matmulDesc;
    HipblasltMatrixLayout _matrixLayoutA;
    HipblasltMatrixLayout _matrixLayoutB;
    HipblasltMatrixLayout _matrixLayoutC;
    std::optional<int64_t> _biasUid;
};

// Number of elements of a strided-batch column-major matrix that hipblasLtMatmul can
// address: per matrix the larger of ld * cols and (cols - 1) * ld + rows, then
// (batchCount - 1) * batchStride + that for the whole batch. A batch stride of 0 with
// batchCount > 1 (a broadcast operand) therefore spans one matrix. Returns 0 for an
// empty matrix and std::nullopt for a negative ld or batch stride or when the count
// does not fit in size_t.
std::optional<size_t> addressedElementCount(
    uint64_t rows, uint64_t cols, int64_t ld, int64_t batchCount, int64_t batchStride);

class MatmulPlan : public IPlan
{
public:
    MatmulPlan(const HipdnnEnginePluginHandle& handle, MatmulParams&& params);
    ~MatmulPlan() override = default;

    MatmulPlan(const MatmulPlan&) = delete;
    MatmulPlan& operator=(const MatmulPlan&) = delete;

    MatmulPlan(MatmulPlan&& other) = default;
    MatmulPlan& operator=(MatmulPlan&& other) = default;

    size_t getWorkspaceSize(const HipdnnEnginePluginHandle& handle) const override;

    // Issues one real hipblasLtMatmul on scratch device buffers so the code object the
    // GEMM needs loads at plan build instead of on the caller's first execute().
    // hipBLASLt loads a code object only through a launch, so a GEMM is the only way to
    // do it. Consequently a plan build allocates device scratch (A, B, C, the workspace
    // and the bias vector, each sized to the addressed span of its layout) and
    // synchronizes the stream, and a plan build on another thread can invalidate a
    // Global-mode stream capture. The cost is bounded by one GEMM and the operand
    // footprint. The warm-up is best effort: when a scratch buffer cannot be sized or
    // allocated, or the GEMM or the synchronization fails, it logs and returns without
    // throwing, and the code object loads on the first execute() as it would without a
    // warm-up. Must run only once per plan, from buildPlan(): isApplicable() and
    // getWorkspaceSize() construct and discard throwaway plans, and calling this there
    // would warm up code nobody executes.
    void warmUpCodeLoad(const HipdnnEnginePluginHandle& handle) const;

    void execute(const HipdnnEnginePluginHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    MatmulParams _params;
    hipblasLtMatmulHeuristicResult_t _heuristicResult;
    size_t _workspaceSize = 0;

    static constexpr float ALPHA = 1.f;
    static constexpr float BETA = 0.f;
};

} // namespace hipblaslt_plugin
