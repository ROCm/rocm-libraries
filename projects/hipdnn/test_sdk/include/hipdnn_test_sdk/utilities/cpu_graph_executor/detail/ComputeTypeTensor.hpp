// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceNotApplicableError.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

// Run-time typed tensors for the CPU reference: a plan templated only on its compute type loads
// each operand into a compute-type copy (same dims and strides) and stores the result back into
// the operand's own storage type. The conversions are the ones the storage-typed kernels used
// (static_cast at load, safeConvert at store), so results are unchanged.
//
// A data type no op has used before is added here once (visitStorageType, loadAs, storeAs);
// after that, an op enables it by changing its rule in reference_rules/.
namespace hipdnn_test_sdk::detail
{

/// Calls `f(T{})` with the native type of a storage type. Throws
/// CpuReferenceNotApplicableError for a type with no native type (INT4, UNSET).
template <typename F>
void visitStorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type, F&& f)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        f(float{});
        return;
    case DataType::DOUBLE:
        f(double{});
        return;
    case DataType::HALF:
        f(hipdnn_data_sdk::types::half{});
        return;
    case DataType::BFLOAT16:
        f(hipdnn_data_sdk::types::bfloat16{});
        return;
    case DataType::FP8_E4M3:
        f(hipdnn_data_sdk::types::fp8_e4m3{});
        return;
    case DataType::FP8_E5M2:
        f(hipdnn_data_sdk::types::fp8_e5m2{});
        return;
    case DataType::FP8_E4M3_FNUZ:
        f(hipdnn_data_sdk::types::fp8_e4m3_fnuz{});
        return;
    case DataType::FP8_E5M2_FNUZ:
        f(hipdnn_data_sdk::types::fp8_e5m2_fnuz{});
        return;
    case DataType::INT32:
        f(int32_t{});
        return;
    case DataType::INT64:
        f(int64_t{});
        return;
    case DataType::INT8:
        f(int8_t{});
        return;
    case DataType::UINT8:
        f(uint8_t{});
        return;
    case DataType::BOOLEAN:
        f(bool{});
        return;
    case DataType::FP8_E8M0:
        f(hipdnn_data_sdk::types::fp8_e8m0{});
        return;
    case DataType::FP4_E2M1:
        f(hipdnn_data_sdk::types::fp4_e2m1{});
        return;
    case DataType::FP6_E2M3:
        f(hipdnn_data_sdk::types::fp6_e2m3{});
        return;
    case DataType::FP6_E3M2:
        f(hipdnn_data_sdk::types::fp6_e3m2{});
        return;
    default:
        throw utilities::CpuReferenceNotApplicableError(
            std::string("CPU reference has no storage conversion for data type ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

/// Calls `f(C{})` with the native compute type: float, double, half or bfloat16. half and
/// bfloat16 round after every operation (their operators compute in float and round back).
template <typename F>
void visitComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type, F&& f)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        f(float{});
        return;
    case DataType::DOUBLE:
        f(double{});
        return;
    case DataType::HALF:
        f(hipdnn_data_sdk::types::half{});
        return;
    case DataType::BFLOAT16:
        f(hipdnn_data_sdk::types::bfloat16{});
        return;
    default:
        throw utilities::CpuReferenceNotApplicableError(
            std::string("CPU reference cannot compute in data type ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

/// Calls `f(C{})` with the native convolution compute type: float, double, half, bfloat16 or
/// int32_t.
template <typename F>
void visitConvComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type, F&& f)
{
    if(type == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32)
    {
        f(int32_t{});
        return;
    }
    visitComputeType(type, std::forward<F>(f));
}

/// A stored value as the compute type: exact static_cast when both are integral; static_cast
/// for floating-point storage into float or double (what the storage-typed kernels did); through
/// float into half or bfloat16 compute (exact for every narrower storage type); through double
/// for integer and boolean storage into floating-point compute; through float for narrower
/// floating-point storage into integer compute.
template <typename ComputeType, typename StorageType>
ComputeType loadAs(const StorageType& value)
{
    if constexpr(std::is_integral_v<ComputeType> && std::is_integral_v<StorageType>)
    {
        return static_cast<ComputeType>(value);
    }
    else if constexpr(std::is_integral_v<StorageType>)
    {
        return safeConvert<ComputeType>(static_cast<double>(value));
    }
    else if constexpr(std::is_floating_point_v<ComputeType> || std::is_same_v<StorageType, float>)
    {
        return static_cast<ComputeType>(value);
    }
    else
    {
        return static_cast<ComputeType>(static_cast<float>(value));
    }
}

/// A compute-type value as the storage type: safeConvert for floating-point storage (round to
/// nearest even; fp8 saturates), truncation toward zero for integers, nonzero for BOOLEAN. A
/// half or bfloat16 compute value goes through float, which holds it exactly. Integral compute
/// types convert directly without a double round-trip.
template <typename StorageType, typename ComputeType>
StorageType storeAs(const ComputeType& value)
{
    if constexpr(std::is_same_v<StorageType, bool>)
    {
        if constexpr(std::is_integral_v<ComputeType>)
        {
            return value != ComputeType{0};
        }
        else
        {
            return static_cast<double>(value) != 0.0;
        }
    }
    else if constexpr(std::is_integral_v<StorageType>)
    {
        if constexpr(std::is_integral_v<ComputeType>)
        {
            return static_cast<StorageType>(value);
        }
        else
        {
            return static_cast<StorageType>(static_cast<double>(value));
        }
    }
    else if constexpr(std::is_floating_point_v<ComputeType> || std::is_integral_v<ComputeType>)
    {
        return safeConvert<StorageType>(value);
    }
    else
    {
        return safeConvert<StorageType>(static_cast<float>(value));
    }
}

/// The number of elements a buffer must hold to address a tensor of `dims` by `strides`: one past
/// the offset of the last element (padding gaps included), 0 when any extent is 0.
inline size_t elementSpace(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    int64_t space = 1;
    for(size_t axis = 0; axis < dims.size(); ++axis)
    {
        if(dims[axis] == 0)
        {
            return 0;
        }
        space += (dims[axis] - 1) * strides[axis];
    }
    return static_cast<size_t>(space);
}

/// A compute-type view of one operand, laid out like the operand (same dims and strides). An
/// operand already stored in the compute type is used in place; any other is converted into a
/// copy at load and back at store.
template <typename ComputeType>
class ComputeTypeTensor
{
public:
    ComputeTypeTensor(const ComputeTypeTensor&) = delete;
    ComputeTypeTensor& operator=(const ComputeTypeTensor&) = delete;
    ComputeTypeTensor(ComputeTypeTensor&&) = default;

    /// An input. A copy converts the logical elements (not padding) of the operand, so it can be
    /// addressed with the operand's strides; its padding slots stay value-initialized.
    static ComputeTypeTensor
        load(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
             const void* data)
    {
        if(isComputeType(attributes.data_type))
        {
            // The kernels take inputs by const reference; the view is never written.
            return ComputeTypeTensor(attributes, const_cast<void*>(data));
        }
        ComputeTypeTensor copy(attributes);
        visitStorageType(attributes.data_type, [&](auto tag) {
            using StorageType = decltype(tag);
            const auto* source = static_cast<const StorageType*>(data);
            auto* target = copy._values.data();
            if(copy._view.isPacked())
            {
                // Every offset of a packed element space is a logical element.
                parallelForRange(copy._values.size(), [&](size_t begin, size_t end) {
                    for(size_t i = begin; i < end; ++i)
                    {
                        target[i] = loadAs<ComputeType>(source[i]);
                    }
                });
                return;
            }
            forEachOffset(attributes.dims, attributes.strides, [&](int64_t offset) {
                target[offset] = loadAs<ComputeType>(source[offset]);
            });
        });
        return copy;
    }

    /// An output; its elements are written by the kernel, then stored.
    static ComputeTypeTensor
        output(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
               void* data)
    {
        if(isComputeType(attributes.data_type))
        {
            return ComputeTypeTensor(attributes, data);
        }
        return ComputeTypeTensor(attributes);
    }

    hipdnn_data_sdk::utilities::ShallowTensor<ComputeType>& tensor()
    {
        return _view;
    }

    /// Converts the logical elements (not padding) of a copy back into the operand's storage
    /// type. An operand used in place already holds the result.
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
            if(_view.isPacked())
            {
                // Every offset of a packed element space is a logical element.
                parallelForRange(_values.size(), [&](size_t begin, size_t end) {
                    for(size_t i = begin; i < end; ++i)
                    {
                        target[i] = storeAs<StorageType>(_values[i]);
                    }
                });
                return;
            }
            forEachOffset(attributes.dims, attributes.strides, [&](int64_t offset) {
                target[offset] = storeAs<StorageType>(_values[static_cast<size_t>(offset)]);
            });
        });
    }

private:
    // Splits [0, count) into contiguous chunks, one per hardware thread, once the range is large
    // enough to pay for the threads.
    template <typename F>
    static void parallelForRange(size_t count, F&& f)
    {
        constexpr size_t MIN_ELEMENTS_PER_THREAD = size_t{1} << 15;
        const size_t hardwareThreads
            = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
        const size_t threads
            = std::min(hardwareThreads, std::max<size_t>(1, count / MIN_ELEMENTS_PER_THREAD));
        if(threads <= 1)
        {
            f(size_t{0}, count);
            return;
        }
        const size_t chunk = (count + threads - 1) / threads;
        std::vector<JoinableThread> workers;
        workers.reserve(threads);
        for(size_t begin = 0; begin < count; begin += chunk)
        {
            workers.emplace_back(f, begin, std::min(count, begin + chunk));
        }
    }

    static bool isComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
    {
        return type == utilities::nativeTypeToDataType<ComputeType>();
    }

    explicit ComputeTypeTensor(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes)
        : _values(elementSpace(attributes.dims, attributes.strides))
        , _view(_values.data(), attributes.dims, attributes.strides)
    {
    }

    ComputeTypeTensor(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
                      void* data)
        : _view(data, attributes.dims, attributes.strides)
        , _borrowed(true)
    {
    }

    template <typename F>
    static void
        forEachOffset(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides, F&& f)
    {
        for(const auto extent : dims)
        {
            if(extent == 0)
            {
                return;
            }
        }
        std::vector<int64_t> index(dims.size(), 0);
        while(true)
        {
            int64_t offset = 0;
            for(size_t axis = 0; axis < dims.size(); ++axis)
            {
                offset += index[axis] * strides[axis];
            }
            f(offset);

            size_t axis = dims.size();
            while(axis > 0)
            {
                --axis;
                if(++index[axis] < dims[axis])
                {
                    break;
                }
                index[axis] = 0;
                if(axis == 0)
                {
                    return;
                }
            }
            if(dims.empty())
            {
                return;
            }
        }
    }

    std::vector<ComputeType> _values;
    hipdnn_data_sdk::utilities::ShallowTensor<ComputeType> _view;
    bool _borrowed = false;
};

} // namespace hipdnn_test_sdk::detail
