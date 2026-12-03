// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowRaggedTensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>

namespace hipdnn_test_sdk::detail
{

/// A FLOAT view of one ragged SDPA operand (logical [B, H, S, D], sequence at SDPA_SEQ_AXIS). An
/// operand already stored as FLOAT is used in place. Any other is converted into a float buffer
/// with the operand's own addressing (the same origins, lengths and strides, so the buffer has the
/// operand's element span); only live rows are read or written, as the ragged container defines
/// them. The conversions are loadAs / storeAs, the ones the storage-typed reference used.
class RaggedFloatTensor
{
public:
    RaggedFloatTensor(const RaggedFloatTensor&) = delete;
    RaggedFloatTensor& operator=(const RaggedFloatTensor&) = delete;
    RaggedFloatTensor(RaggedFloatTensor&&) = default;

    /// An input: every live element is converted.
    static RaggedFloatTensor
        load(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
             void* data,
             const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedOffset,
             const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedLength)
    {
        RaggedFloatTensor result(attributes, data, raggedOffset, raggedLength);
        if(result._borrowed)
        {
            return result;
        }
        visitStorageType(attributes.data_type, [&](auto tag) {
            using StorageType = decltype(tag);
            const auto* source = static_cast<const StorageType*>(data);
            float* target = result._values.data();
            result.forEachLiveOffset(attributes, [&](int64_t offset) {
                target[offset] = loadAs<float>(source[offset]);
            });
        });
        return result;
    }

    /// An output: the reference writes its live elements, then store() converts them.
    static RaggedFloatTensor
        output(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
               void* data,
               const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedOffset,
               const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedLength)
    {
        return RaggedFloatTensor(attributes, data, raggedOffset, raggedLength);
    }

    hipdnn_data_sdk::utilities::ShallowRaggedTensor<float>& tensor()
    {
        return _tensor;
    }

    /// Converts the live elements of a copy back into the operand's storage type. An operand used
    /// in place already holds the result.
    void store(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
               void* data) const
    {
        if(_borrowed)
        {
            return;
        }
        visitStorageType(attributes.data_type, [&](auto tag) {
            using StorageType = decltype(tag);
            auto* target = static_cast<StorageType*>(data);
            const float* source = _values.data();
            forEachLiveOffset(attributes, [&](int64_t offset) {
                target[offset] = storeAs<StorageType>(source[offset]);
            });
        });
    }

private:
    RaggedFloatTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
                      void* data,
                      const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedOffset,
                      const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedLength)
        : _borrowed(attributes.data_type == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        , _values(_borrowed ? size_t{0}
                            : elementSpace(attributes, data, raggedOffset, raggedLength))
        , _tensor(_borrowed ? data : static_cast<void*>(_values.data()),
                  attributes.dims,
                  attributes.strides,
                  hipdnn_data_sdk::utilities::SDPA_SEQ_AXIS,
                  raggedOffset,
                  std::nullopt,
                  attributes.ragged_offset_multiplier,
                  raggedLength)
    {
    }

    // The addressed element span of the operand. The probe never reads the buffer; it gives the
    // ragged container's validation and footprint for any element type.
    static size_t
        elementSpace(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
                     void* data,
                     const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedOffset,
                     const std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>& raggedLength)
    {
        const hipdnn_data_sdk::utilities::ShallowRaggedTensor<uint8_t> probe(
            data,
            attributes.dims,
            attributes.strides,
            hipdnn_data_sdk::utilities::SDPA_SEQ_AXIS,
            raggedOffset,
            std::nullopt,
            attributes.ragged_offset_multiplier,
            raggedLength);
        return probe.elementSpace();
    }

    // Calls f(offset) with the element offset of every live element: for batch b, head h, row
    // s < length[b], column d, offset = origin[b] + h * stride[1] + s * stride[2] + d * stride[3].
    template <typename F>
    void
        forEachLiveOffset(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
                          F&& f) const
    {
        if(attributes.dims.size() != 4 || attributes.strides.size() != 4)
        {
            throw std::invalid_argument("RaggedFloatTensor: a ragged SDPA operand must be rank 4");
        }
        const auto info = _tensor.raggedIterationInfo();
        for(size_t b = 0; b < info->lengths.size(); ++b)
        {
            for(int64_t h = 0; h < attributes.dims[1]; ++h)
            {
                for(int64_t s = 0; s < info->lengths[b]; ++s)
                {
                    const int64_t row
                        = info->origins[b] + h * attributes.strides[1] + s * attributes.strides[2];
                    for(int64_t d = 0; d < attributes.dims[3]; ++d)
                    {
                        f(row + d * attributes.strides[3]);
                    }
                }
            }
        }
    }

    bool _borrowed;
    std::vector<float> _values;
    hipdnn_data_sdk::utilities::ShallowRaggedTensor<float> _tensor;
};

} // namespace hipdnn_test_sdk::detail
