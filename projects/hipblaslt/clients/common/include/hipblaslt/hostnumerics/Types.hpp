// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Product-private hipBLASLt adapter.

#include "datatype_interface.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/library_types.h>
#include <hipblaslt/hipblaslt-export.h>
#include <hipblaslt/hipblaslt-types.h>
#include <limits>
#include <memory>
#include <optional>
#include <roc/hostnumerics/tensor.hpp>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hipblaslt::hostnumerics
{
    using ::roc::hostnumerics::Layout;
    using ::roc::hostnumerics::nativeScalarType;
    using ::roc::hostnumerics::ScalarType;
    using ::roc::hostnumerics::scalarTypeInfo;
    using ::roc::hostnumerics::storageBytesForLayout;
    using ::roc::hostnumerics::Tensor;

    // Conversion of host scalars (alpha, beta, scales) and of values read back for
    // validation: integers truncate and wrap as a C++ cast does, and narrow floating
    // formats round to nearest even.
    inline constexpr ::roc::hostnumerics::ScalarConversionOptions castConversion{
        ::roc::hostnumerics::IntegerRounding::TowardZero,
        ::roc::hostnumerics::IntegerOverflow::ModuloWrap};

    // ScalarType is the conversion hub for HostNumerics. Each external type
    // system maps to it once; runtime dispatch should not add pairwise
    // hipDataType-to-C++-type mappings.
    inline std::optional<ScalarType> getScalarType(hipDataType type) noexcept
    {
        // hipBLASLt also defines integer-valued extension constants that are not
        // members of hipDataType (for example HIP_R_8F_E5M3_EXT). Normalize the
        // discriminant once so enum values and extension values share one table.
        switch(static_cast<int>(type))
        {
        case HIP_R_8U:
            return ScalarType::UInt8;
        case HIP_R_4I:
            return ScalarType::Int4;
        case HIP_R_8I:
            return ScalarType::Int8;
        case HIP_R_16U:
            return ScalarType::UInt16;
        case HIP_R_16I:
            return ScalarType::Int16;
        case HIP_R_32U:
            return ScalarType::UInt32;
        case HIP_R_32I:
            return ScalarType::Int32;
        case HIP_R_64U:
            return ScalarType::UInt64;
        case HIP_R_64I:
            return ScalarType::Int64;
        case HIP_R_16F:
            return ScalarType::Float16;
        case HIP_R_16BF:
            return ScalarType::BFloat16;
        case HIP_R_32F:
            return ScalarType::Float32;
        case HIP_R_64F:
            return ScalarType::Float64;
        case HIP_C_32F:
            return ScalarType::ComplexFloat32;
        case HIP_C_64F:
            return ScalarType::ComplexFloat64;
        case HIP_R_8F_E4M3:
            return ScalarType::Float8E4M3;
        case HIP_R_8F_E5M2:
            return ScalarType::Float8E5M2;
        case HIP_R_8F_E4M3_FNUZ:
            return ScalarType::Float8E4M3Fnuz;
        case HIP_R_8F_E5M2_FNUZ:
            return ScalarType::Float8E5M2Fnuz;
        case HIP_R_8F_UE8M0:
            return ScalarType::E8M0;
        case HIP_R_6F_E2M3_EXT:
            return ScalarType::Float6E2M3;
        case HIP_R_6F_E3M2_EXT:
            return ScalarType::Float6E3M2;
        case HIP_R_4F_E2M1_EXT:
            return ScalarType::Float4E2M1;
        case HIP_R_8F_E5M3_EXT:
            return ScalarType::E5M3;
        default:
            return std::nullopt;
        }
    }

    inline ScalarType scalarType(hipDataType type)
    {
        if(const auto mapped = getScalarType(type))
            return *mapped;
        throw std::runtime_error("hipBLASLt data type has no HostNumerics scalar mapping.");
    }

    // HIP_C_16F and HIP_C_16BF elements interleave an FP16 or BF16 real and imaginary
    // component and have no HostNumerics scalar type. The client initializes, stores and
    // checks their components and computes with exactly decoded ComplexFloat32 values.
    inline std::optional<ScalarType> getInterleavedComplexComponentType(hipDataType type) noexcept
    {
        switch(type)
        {
        case HIP_C_16F:
            return ScalarType::Float16;
        case HIP_C_16BF:
            return ScalarType::BFloat16;
        default:
            return std::nullopt;
        }
    }

    // The type that holds values of `type` in host computations.
    inline ScalarType decodedScalarType(hipDataType type)
    {
        return getInterleavedComplexComponentType(type) ? ScalarType::ComplexFloat32
                                                        : scalarType(type);
    }

    template <typename T>
    constexpr ScalarType scalarType()
    {
        using Type = std::remove_cv_t<T>;

        if constexpr(std::disjunction_v<std::is_same<Type, uint8_t>,
                                        std::is_same<Type, int8_t>,
                                        std::is_same<Type, int32_t>,
                                        std::is_same<Type, float>,
                                        std::is_same<Type, double>,
                                        std::is_same<Type, std::complex<float>>,
                                        std::is_same<Type, std::complex<double>>>)
            return nativeScalarType<Type>;
        else if constexpr(std::is_same_v<Type, char>)
            return std::is_signed_v<char> ? ScalarType::Int8 : ScalarType::UInt8;
        else if constexpr(std::is_same_v<Type, hipblasLtHalf>)
            return ScalarType::Float16;
        else if constexpr(std::is_same_v<Type, hip_bfloat16>)
            return ScalarType::BFloat16;
        else if constexpr(std::is_same_v<Type, hipblaslt_f8>)
            return ScalarType::Float8E4M3;
        else if constexpr(std::is_same_v<Type, hipblaslt_bf8>)
            return ScalarType::Float8E5M2;
        else if constexpr(std::is_same_v<Type, hipblaslt_f8_fnuz>)
            return ScalarType::Float8E4M3Fnuz;
        else if constexpr(std::is_same_v<Type, hipblaslt_bf8_fnuz>)
            return ScalarType::Float8E5M2Fnuz;
        else if constexpr(std::is_same_v<Type, hipblaslt_e8>)
            return ScalarType::E8M0;
        else
            static_assert(!sizeof(Type), "C++ type has no HostNumerics scalar mapping.");
    }

    template <typename T>
    inline ::roc::hostnumerics::Tensor encodedScalar(const T& value)
    {
        return ::roc::hostnumerics::Tensor::copyEncodedBackingStorage(
            scalarType<T>(),
            ::roc::hostnumerics::Layout::contiguousLastDimensionFastest({}),
            std::as_bytes(std::span<const T>(&value, 1)));
    }

    inline ::roc::hostnumerics::Tensor scalarValue(const computeTypeInterface& value,
                                                   hipDataType                 type)
    {
        switch(type)
        {
        case HIP_C_32F:
            return encodedScalar(value.cf);
        case HIP_C_64F:
            return encodedScalar(value.cd);
        case HIP_R_16F:
            return encodedScalar(value.f16);
        case HIP_R_32F:
            return encodedScalar(value.f32);
        case HIP_R_64F:
            return encodedScalar(value.f64);
        case HIP_R_32I:
            return encodedScalar(value.i32);
        default:
            throw std::runtime_error(
                "hipBLASLt coefficient type has no HostNumerics scalar mapping.");
        }
    }

    inline ::roc::hostnumerics::Tensor scalarValue(const void* storage, hipDataType type);

    inline ::roc::hostnumerics::Tensor realOnlyScalarValue(const void* storage, hipDataType type)
    {
        if(storage == nullptr)
            throw std::runtime_error("Cannot read a HostNumerics scalar from null storage.");
        if(type == HIP_C_32F)
        {
            const auto value = static_cast<const std::complex<float>*>(storage)->real();
            return encodedScalar(std::complex<float>{value, 0.0f});
        }
        if(type == HIP_C_64F)
        {
            const auto value = static_cast<const std::complex<double>*>(storage)->real();
            return encodedScalar(std::complex<double>{value, 0.0});
        }
        return scalarValue(storage, type);
    }

    inline ::roc::hostnumerics::Tensor scalarValue(const void* storage, hipDataType type)
    {
        if(storage == nullptr)
            throw std::runtime_error("Cannot read a HostNumerics scalar from null storage.");
        const ScalarType scalar = scalarType(type);
        const size_t     bytes  = (scalarTypeInfo(scalar).storageBits + 7U) / 8U;
        return ::roc::hostnumerics::Tensor::copyEncodedBackingStorage(
            scalar,
            ::roc::hostnumerics::Layout::contiguousLastDimensionFastest({}),
            std::span<const std::byte>(static_cast<const std::byte*>(storage), bytes));
    }

    inline ScalarType referenceAccumulatorType(hipDataType coefficientType)
    {
        // Integer hipBLASLt reference GEMM historically uses wide host
        // arithmetic. F16 coefficients use an F32 host accumulator.
        if(coefficientType == HIP_R_32I)
            return ScalarType::Float64;
        if(coefficientType == HIP_R_16F)
            return ScalarType::Float32;
        return scalarType(coefficientType);
    }

    inline ScalarType referenceComputeType(hipDataType type)
    {
        return type == HIP_R_32I ? ScalarType::Float64 : scalarType(type);
    }

    namespace detail
    {
        inline ptrdiff_t componentOffset(ptrdiff_t elementOffset)
        {
            if(elementOffset > std::numeric_limits<ptrdiff_t>::max() / 2
               || elementOffset < std::numeric_limits<ptrdiff_t>::min() / 2)
                throw std::overflow_error("Interleaved complex component offset overflows.");
            return 2 * elementOffset;
        }
    } // namespace detail

    // Views the interleaved complex elements of a column-major `layout` as a real matrix with
    // twice as many rows: element (i, j) has its real component in row 2i and its imaginary
    // component in row 2i + 1.
    inline Layout interleavedComplexRowsLayout(const Layout& layout)
    {
        const auto elementDimensions = layout.shape().dimensions();
        if(elementDimensions.empty() || (elementDimensions[0] > 1 && layout.stride(0) != 1))
            throw std::invalid_argument("Interleaved complex rows require a unit row stride.");
        if(elementDimensions[0] > std::numeric_limits<size_t>::max() / 2)
            throw std::overflow_error("Interleaved complex row count overflows.");
        std::vector<size_t>    dimensions(elementDimensions.begin(), elementDimensions.end());
        std::vector<ptrdiff_t> strides{1};
        dimensions[0] *= 2;
        for(size_t axis = 1; axis < dimensions.size(); ++axis)
            strides.push_back(detail::componentOffset(layout.stride(axis)));
        return Layout(::roc::hostnumerics::Shape(std::move(dimensions)),
                      std::move(strides),
                      detail::componentOffset(layout.offset()));
    }

    // Adds a trailing axis of extent 2 that selects the real or the imaginary component of
    // each interleaved complex element of `layout`.
    inline Layout interleavedComplexComponentsLayout(const Layout& layout)
    {
        const auto             elementDimensions = layout.shape().dimensions();
        std::vector<size_t>    dimensions(elementDimensions.begin(), elementDimensions.end());
        std::vector<ptrdiff_t> strides;
        strides.reserve(dimensions.size() + 1);
        for(size_t axis = 0; axis < dimensions.size(); ++axis)
            strides.push_back(detail::componentOffset(layout.stride(axis)));
        dimensions.push_back(2);
        strides.push_back(1);
        return Layout(::roc::hostnumerics::Shape(std::move(dimensions)),
                      std::move(strides),
                      detail::componentOffset(layout.offset()));
    }

    // Decodes components laid out by interleavedComplexComponentsLayout exactly to
    // contiguous ComplexFloat32 values with the leading shape.
    inline Tensor decodeInterleavedComplex(const Tensor& components)
    {
        const auto componentDimensions = components.shape().dimensions();
        if(componentDimensions.empty() || componentDimensions.back() != 2)
            throw std::invalid_argument(
                "Interleaved complex components require a trailing axis of extent 2.");
        auto widened = std::make_shared<Tensor>(
            components.copyConvertedTo(ScalarType::Float32,
                                       Layout::contiguousLastDimensionFastest(components.shape()),
                                       castConversion));
        const std::vector<size_t> dimensions(componentDimensions.begin(),
                                             componentDimensions.end() - 1);
        const auto                storage = widened->rawEncodedBackingStorage();
        return Tensor::shareExternalMutableBackingStorage(
            ScalarType::ComplexFloat32,
            Layout::contiguousLastDimensionFastest(::roc::hostnumerics::Shape(dimensions)),
            std::move(widened),
            storage);
    }

    // Rounds each component of the ComplexFloat32 `values` once into `components`, which has
    // the shape of `values` and a trailing axis of extent 2.
    inline void encodeInterleavedComplex(const Tensor& values, const Tensor& components)
    {
        if(values.type() != ScalarType::ComplexFloat32)
            throw std::invalid_argument("Interleaved complex values must be ComplexFloat32.");
        // A ComplexFloat32 element stores its real and imaginary Float32 components in order.
        const Tensor parts = Tensor::shareExternalMutableBackingStorage(
            ScalarType::Float32,
            interleavedComplexComponentsLayout(values.layout()),
            std::make_shared<Tensor>(values),
            values.rawEncodedBackingStorage());
        components.copyLogicalElementsFrom(
            parts.copyConvertedTo(components.type(), castConversion));
    }

    // Copies an encoded buffer into Tensor-owned storage. The explicit-byte
    // overload preserves product padding beyond the bytes addressed by layout.
    inline ::roc::hostnumerics::Tensor copyTensorFromEncodedStorage(const void* data,
                                                                    size_t      storageBytes,
                                                                    ScalarType  type,
                                                                    Layout      layout)
    {
        if(data == nullptr && storageBytes != 0)
            throw std::runtime_error("Cannot copy a Tensor from null hipBLASLt encoded storage.");
        return ::roc::hostnumerics::Tensor::copyEncodedBackingStorage(
            type,
            std::move(layout),
            std::span<const std::byte>(static_cast<const std::byte*>(data), storageBytes));
    }

    inline ::roc::hostnumerics::Tensor
        copyTensorFromEncodedStorage(const void* data, ScalarType type, Layout layout)
    {
        const size_t storageBytes = storageBytesForLayout(type, layout);
        return copyTensorFromEncodedStorage(data, storageBytes, type, std::move(layout));
    }

    template <typename T>
    ::roc::hostnumerics::Tensor
        copyTensorFromEncodedStorage(const T* data, size_t elements, Layout layout)
    {
        constexpr ScalarType type = scalarType<T>();
        static_assert(scalarTypeInfo(type).storageBits == sizeof(T) * 8,
                      "External C++ type does not store one scalar per object.");
        if(elements > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::runtime_error("hipBLASLt encoded storage byte count overflow.");
        return copyTensorFromEncodedStorage(data, elements * sizeof(T), type, std::move(layout));
    }

    // Copies the Tensor's complete encoded backing storage, including retained
    // product padding, into a caller-owned buffer.
    inline void copyTensorEncodedBackingStorageToBuffer(void*  data,
                                                        size_t storageBytes,
                                                        const ::roc::hostnumerics::Tensor& tensor)
    {
        const auto source = tensor.rawEncodedBackingStorage();
        if(source.size() > storageBytes)
            throw std::runtime_error("Tensor storage exceeds destination capacity.");
        if(data == nullptr && !source.empty())
            throw std::runtime_error("Cannot copy Tensor storage to a null buffer.");
        if(!source.empty())
            std::memcpy(data, source.data(), source.size());
    }

    template <typename T>
    void copyTensorEncodedBackingStorageToBuffer(T*                                 data,
                                                 size_t                             elements,
                                                 const ::roc::hostnumerics::Tensor& tensor)
    {
        if(elements > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::runtime_error("hipBLASLt encoded storage byte count overflow.");
        copyTensorEncodedBackingStorageToBuffer(
            static_cast<void*>(data), elements * sizeof(T), tensor);
    }
} // namespace hipblaslt::hostnumerics
