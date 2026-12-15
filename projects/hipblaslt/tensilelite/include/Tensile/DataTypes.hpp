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

#include <array>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

#include <Tensile/Comparison.hpp>
#include <Tensile/DataTypes_BFloat16.hpp>
#include <Tensile/EnumStrings.hpp>
#include <rocisa/include/enum.hpp>
// Using hip header for both NANOO and OCP data types
#include <tensilelitehost/export.h>

#if defined(__HIPCC__)
#include <hip/hip_fp8.h>
#endif

#include <Tensile/DataTypes_Float8_BFloat8.hpp>
#include <Tensile/DataTypes_Half.hpp>
#include <Tensile/DataTypes_Int8.hpp>
#include <Tensile/DataTypes_Int8x4.hpp>
#include <Tensile/DataTypes_XFloat32.hpp>
#include <Tensile/DataTypes_Float6.hpp>
#include <Tensile/DataTypes_BFloat6.hpp>
#include <Tensile/DataTypes_Float4.hpp>
#include <Tensile/DataTypes_Int4.hpp>
#include <Tensile/DataTypes_ComplexLowPrecision.hpp>
#include <Tensile/DataTypes_E8.hpp>
#include <Tensile/DataTypes_E5M3.hpp>

namespace rocisa
{
    /**
 * \ingroup Tensile
 * \defgroup DataTypes Data Type Info
 *
 * @brief Definitions and metadata on supported data types.
 */

    /**
 * \ingroup DataTypes
 * @{
 */

    TENSILELITEHOST_EXPORT std::string   TypeAbbrev(rocisa::DataType d);
    TENSILELITEHOST_EXPORT float         GetElementSize(rocisa::DataType d);
    TENSILELITEHOST_EXPORT std::ostream& operator<<(std::ostream& stream, rocisa::DataType const& t);
    TENSILELITEHOST_EXPORT std::istream& operator>>(std::istream& stream, rocisa::DataType& t);

} // namespace rocisa

namespace TensileLite
{
    TENSILELITEHOST_EXPORT std::string ToString(rocisa::DataType d);
    /**
 * \ingroup DataTypes
 * \brief Runtime accessible data type metadata
 */
    struct TENSILELITEHOST_EXPORT DataTypeInfo
    {
        static DataTypeInfo const& Get(int index);
        static DataTypeInfo const& Get(rocisa::DataType t);
        static DataTypeInfo const& Get(std::string const& str);

        rocisa::DataType dataType;
        std::string      name;
        std::string      abbrev;

        float  elementSize;
        size_t packing;

        bool isComplex;
        bool isIntegral;

    private:
        static void registerAllTypeInfo();
        static void registerAllTypeInfoOnce();
        static void registerThinOcpFpTypesWhenNoExtOcp();

        template <typename T>
        static void registerTypeInfo();

        static void addInfoObject(DataTypeInfo const& info);

        static std::map<rocisa::DataType, DataTypeInfo>* getData();
        static std::map<std::string, rocisa::DataType>*  getTypeNames();
    };

    /**
 * \ingroup DataTypes
 * \brief Compile-time accessible data type metadata.
 */
    template <typename T>
    struct TypeInfo
    {
    };

    template <typename T,
              rocisa::DataType T_Enum,
              int              T_Packing,
              bool             T_IsComplex,
              bool             T_IsIntegral>
    struct BaseTypeInfo
    {
        constexpr static rocisa::DataType Enum = T_Enum;

        /// Bytes of one element.
        constexpr static float ElementSize = float(sizeof(T)) / float(T_Packing);
        
        /// Number of elements packed.
        constexpr static size_t Packing = T_Packing;

        constexpr static bool IsComplex  = T_IsComplex;
        constexpr static bool IsIntegral = T_IsIntegral;

        static inline std::string Name()
        {
            return ToString(Enum);
        }
        static inline std::string Abbrev()
        {
            return TypeAbbrev(Enum);
        }
    };

    template <typename T,
              rocisa::DataType T_Enum,
              int              T_Packing,
              bool             T_IsComplex,
              bool             T_IsIntegral>
    constexpr rocisa::DataType BaseTypeInfo<T, T_Enum, T_Packing, T_IsComplex, T_IsIntegral>::Enum;
    template <typename T,
              rocisa::DataType T_Enum,
              int              T_Packing,
              bool             T_IsComplex,
              bool             T_IsIntegral>
    constexpr float BaseTypeInfo<T, T_Enum, T_Packing, T_IsComplex, T_IsIntegral>::ElementSize;
    template <typename T,
              rocisa::DataType T_Enum,
              int              T_Packing,
              bool             T_IsComplex,
              bool             T_IsIntegral>
    constexpr size_t BaseTypeInfo<T, T_Enum, T_Packing, T_IsComplex, T_IsIntegral>::Packing;

    template <typename T,
              rocisa::DataType T_Enum,
              int              T_Packing,
              bool             T_IsComplex,
              bool             T_IsIntegral>
    constexpr bool BaseTypeInfo<T, T_Enum, T_Packing, T_IsComplex, T_IsIntegral>::IsComplex;
    template <typename T,
              rocisa::DataType T_Enum,
              int              T_Packing,
              bool             T_IsComplex,
              bool             T_IsIntegral>
    constexpr bool BaseTypeInfo<T, T_Enum, T_Packing, T_IsComplex, T_IsIntegral>::IsIntegral;

    template <>
    struct TypeInfo<float> : public BaseTypeInfo<float, rocisa::DataType::Float, 1, false, false>
    {
    };
    template <>
    struct TypeInfo<double> : public BaseTypeInfo<double, rocisa::DataType::Double, 1, false, false>
    {
    };
    template <>
    struct TypeInfo<std::complex<float>>
        : public BaseTypeInfo<std::complex<float>, rocisa::DataType::ComplexFloat, 1, true, false>
    {
    };
    template <>
    struct TypeInfo<std::complex<double>>
        : public BaseTypeInfo<std::complex<double>, rocisa::DataType::ComplexDouble, 1, true, false>
    {
    };

    template <>
    struct TypeInfo<Int8x4> : public BaseTypeInfo<Int8x4, rocisa::DataType::Int8x4, 4, false, true>
    {
    };

    template <>
    struct TypeInfo<int32_t> : public BaseTypeInfo<int32_t, rocisa::DataType::Int32, 1, false, true>
    {
    };

    template <>
    struct TypeInfo<int64_t> : public BaseTypeInfo<int64_t, rocisa::DataType::Int64, 1, false, true>
    {
    };

    template <>
    struct TypeInfo<Half> : public BaseTypeInfo<Half, rocisa::DataType::Half, 1, false, false>
    {
    };
    template <>
    struct TypeInfo<BFloat16>
        : public BaseTypeInfo<BFloat16, rocisa::DataType::BFloat16, 1, false, false>
    {
    };
    template <>
    struct TypeInfo<ComplexHalf>
        : public BaseTypeInfo<ComplexHalf, rocisa::DataType::ComplexHalf, 1, true, false>
    {
    };
    template <>
    struct TypeInfo<ComplexBFloat16>
        : public BaseTypeInfo<ComplexBFloat16, rocisa::DataType::ComplexBFloat16, 1, true, false>
    {
    };

    // Enum rocisa::DataType::Int8 maps to int8_t, struct TensileLite::Int8 is only used for LogTensor now
    template <>
    struct TypeInfo<int8_t> : public BaseTypeInfo<int8_t, rocisa::DataType::Int8, 1, false, true>
    {
    };

    template <>
    struct TypeInfo<Int8> : public BaseTypeInfo<Int8, rocisa::DataType::Int8, 1, false, true>
    {
    };

    template <>
    struct TypeInfo<Float8> : public BaseTypeInfo<Float8, rocisa::DataType::Float8, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<BFloat8>
        : public BaseTypeInfo<BFloat8, rocisa::DataType::BFloat8, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<Float8_fnuz>
        : public BaseTypeInfo<Float8_fnuz, rocisa::DataType::Float8_fnuz, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<BFloat8_fnuz>
        : public BaseTypeInfo<BFloat8_fnuz, rocisa::DataType::BFloat8_fnuz, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<XFloat32>
        : public BaseTypeInfo<XFloat32, rocisa::DataType::XFloat32, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<Float8BFloat8>
        : public BaseTypeInfo<Float8BFloat8, rocisa::DataType::Float8BFloat8, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<BFloat8Float8>
        : public BaseTypeInfo<BFloat8Float8, rocisa::DataType::BFloat8Float8, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<Float8BFloat8_fnuz> : public BaseTypeInfo<Float8BFloat8_fnuz,
                                                              rocisa::DataType::Float8BFloat8_fnuz,
                                                              1,
                                                              false,
                                                              false>
    {
    };

    template <>
    struct TypeInfo<BFloat8Float8_fnuz> : public BaseTypeInfo<BFloat8Float8_fnuz,
                                                              rocisa::DataType::BFloat8Float8_fnuz,
                                                              1,
                                                              false,
                                                              false>
    {
    };

#ifdef _WIN32
    template <>
    struct TypeInfo<Float6> : public BaseTypeInfo<Float6, rocisa::DataType::Float6, 1, false, false>
    {
    };
    template <>
    struct TypeInfo<BFloat6> : public BaseTypeInfo<BFloat6, rocisa::DataType::BFloat6, 1, false, false>
    {
    };
    template <>
    struct TypeInfo<Float4> : public BaseTypeInfo<Float4, rocisa::DataType::Float4, 1, false, false>
    {
    };
#else // _WIN32
    template <>
    struct TypeInfo<Float6x32> : public BaseTypeInfo<Float6x32, rocisa::DataType::Float6, 32, false, false>
    {
    };
    template <>
    struct TypeInfo<BFloat6x32> : public BaseTypeInfo<BFloat6x32, rocisa::DataType::BFloat6, 32, false, false>
    {
    };
    template <>
    struct TypeInfo<Float4x2> : public BaseTypeInfo<Float4x2, rocisa::DataType::Float4, 2, false, false>
    {
    };
#endif // _WIN32
    // w4a16 weights. Plain storage (not a HIP arithmetic type), so unlike the
    // fp4/fp6 types this is available on Windows too.
    template <>
    struct TypeInfo<Int4x2> : public BaseTypeInfo<Int4x2, rocisa::DataType::Int4, 2, false, true>
    {
    };
    template <>
    struct TypeInfo<E8>
        : public BaseTypeInfo<E8, rocisa::DataType::E8, 1, false, false>
    {
    };

    template <>
    struct TypeInfo<E5M3>
        : public BaseTypeInfo<E5M3, rocisa::DataType::E5M3, 1, false, false>
    {
    };

    // Variant for constants
    using ConstantVariant = std::variant<float,
                                         double,
                                         std::complex<float>,
                                         std::complex<double>,
                                         Half,
                                         Int8x4,
                                         int32_t,
                                         int64_t,
                                         BFloat16,
                                         Float8,
                                         BFloat8,
                                         Float8_fnuz,
                                         BFloat8_fnuz,
                                         int8_t,
#ifndef _WIN32
                                         Float6x32,
                                         BFloat6x32,
                                         Float4x2,
#endif // !_WIN32
                                         E8>;

    // Convert variants to type T
    template <typename T>
    typename std::enable_if<
        std::is_same<float, T>::value || std::is_same<double, T>::value
            || std::is_same<Half, T>::value || std::is_same<int32_t, T>::value
            || std::is_same<BFloat16, T>::value || std::is_same<int8_t, T>::value
            || std::is_same<Float8, T>::value || std::is_same<BFloat8, T>::value
            || std::is_same<Float8_fnuz, T>::value || std::is_same<BFloat8_fnuz, T>::value,
        T>::type
        constVariantCast(const ConstantVariant& val)
    {
        switch(val.index())
        {
        case static_cast<int>(rocisa::DataType::Float):
            return static_cast<T>(*std::get_if<float>(&val));
        case static_cast<int>(rocisa::DataType::Double):
            return static_cast<T>(*std::get_if<double>(&val));
        case static_cast<int>(rocisa::DataType::Half):
            return static_cast<T>(*std::get_if<Half>(&val));
        case static_cast<int>(rocisa::DataType::Int32):
            return static_cast<T>(*std::get_if<int32_t>(&val));
        case static_cast<int>(rocisa::DataType::BFloat16):
            return static_cast<T>(*std::get_if<BFloat16>(&val));
        case static_cast<int>(rocisa::DataType::Int8):
            return static_cast<T>(*std::get_if<int8_t>(&val));
        case static_cast<int>(rocisa::DataType::Float8):
            return static_cast<T>(*std::get_if<Float8>(&val));
        case static_cast<int>(rocisa::DataType::BFloat8):
            return static_cast<T>(*std::get_if<BFloat8>(&val));
        case static_cast<int>(rocisa::DataType::Float8_fnuz):
            return static_cast<T>(*std::get_if<Float8_fnuz>(&val));
        case static_cast<int>(rocisa::DataType::BFloat8_fnuz):
            return static_cast<T>(*std::get_if<BFloat8_fnuz>(&val));
        default:
            throw std::runtime_error("Unsupported variant cast type.");
        }
    }

    template <typename T>
    typename std::enable_if<std::is_same<std::complex<double>, T>::value
                                || std::is_same<std::complex<float>, T>::value,
                            T>::type
        constVariantCast(const ConstantVariant& val)
    {
        switch(val.index())
        {
        case static_cast<int>(rocisa::DataType::Float):
            return static_cast<T>(*std::get_if<float>(&val));
        case static_cast<int>(rocisa::DataType::Double):
            return static_cast<T>(*std::get_if<double>(&val));
        case static_cast<int>(rocisa::DataType::ComplexFloat):
            return static_cast<T>(*std::get_if<std::complex<float>>(&val));
        case static_cast<int>(rocisa::DataType::ComplexDouble):
            return static_cast<T>(*std::get_if<std::complex<double>>(&val));
        default:
            throw std::runtime_error("Unsupported variant cast type.");
        }
    }

    template <typename T>
    typename std::enable_if<std::is_same<Int8x4, T>::value, T>::type
        constVariantCast(const ConstantVariant& val)
    {
        return static_cast<T>(*std::get_if<Int8x4>(&val));
    }

#ifndef _WIN32
    // Convert variants to type T
    template <typename T>
    typename std::enable_if<std::is_same<Float6x32, T>::value, T>::type
        constVariantCast(const ConstantVariant& val)
    {
        switch(val.index())
        {
        case static_cast<int>(rocisa::DataType::Float6):
            return static_cast<T>(*std::get_if<Float6x32>(&val));
        default:
            throw std::runtime_error("Unsupported variant cast type.");
        }
    }

    // Convert variants to type T
    template <typename T>
    typename std::enable_if<std::is_same<BFloat6x32, T>::value, T>::type
        constVariantCast(const ConstantVariant& val)
    {
        switch(val.index())
        {
        case static_cast<int>(rocisa::DataType::BFloat6):
            return static_cast<T>(*std::get_if<BFloat6x32>(&val));
        default:
            throw std::runtime_error("Unsupported variant cast type.");
        }
    }

    // Convert variants to type T
    template <typename T>
    typename std::enable_if<std::is_same<Float4x2, T>::value, T>::type
        constVariantCast(const ConstantVariant& val)
    {
        switch(val.index())
        {
        case static_cast<int>(rocisa::DataType::Float4):
            return static_cast<T>(*std::get_if<Float4x2>(&val));
        default:
            throw std::runtime_error("Unsupported variant cast type.");
        }
    }
#endif // !_WIN32

    TENSILELITEHOST_EXPORT std::string ToString(ConstantVariant d);
    TENSILELITEHOST_EXPORT bool        CompareValue(const ConstantVariant& d, double value);

    TENSILELITEHOST_EXPORT size_t multiplyElementSize(size_t element, float elementSize);

    enum CustomArgType
    {
        int8,
        uint8,
        int16,
        uint16,
        int32,
        uint32,
        int64,
        uint64,
        float4,
        float6,
        float8,
        bfloat8,
        float16,
        bfloat16,
        float32,
        tfloat32,
        float64,
        // Complex types?
        boolean,
        address,
        CustomArgType_Count,
    };

    template <>
    struct EnumStringTraits<CustomArgType>
    {
        static constexpr std::string_view typeName = "CustomArgType";
        static constexpr auto entries = std::to_array<EnumStringEntry<CustomArgType>>(
            {
                {CustomArgType::int8, "int8"},
                {CustomArgType::uint8, "uint8"},
                {CustomArgType::int16, "int16"},
                {CustomArgType::uint16, "uint16"},
                {CustomArgType::int32, "int32"},
                {CustomArgType::uint32, "uint32"},
                {CustomArgType::int64, "int64"},
                {CustomArgType::uint64, "uint64"},
                {CustomArgType::float4, "float4"},
                {CustomArgType::float6, "float6"},
                {CustomArgType::float8, "float8"},
                {CustomArgType::bfloat8, "bfloat8"},
                {CustomArgType::float16, "float16"},
                {CustomArgType::bfloat16, "bfloat16"},
                {CustomArgType::float32, "float32"},
                {CustomArgType::tfloat32, "tfloat32"},
                {CustomArgType::float64, "float64"},
                {CustomArgType::boolean, "boolean"},
                {CustomArgType::address, "address"},
            });
    };

    static_assert(EnumStrings<CustomArgType>::size()
                  == static_cast<std::size_t>(CustomArgType_Count));

    /**
 * @}
 */
} // namespace TensileLite
