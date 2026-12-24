/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include <cstring>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Tensile/DataTypes.hpp>
#include <tensilelitehost/export.h>

namespace TensileLite
{
    template <typename T>
    class KernelArgumentsContainer
    {
    public:
        void setPointer(void* pointer, size_t size)
        {
            m_data     = (T*)pointer;
            m_dataSize = size;
        }

        void reserve(size_t maxSize)
        {
            m_maxSize = maxSize;
            if(!m_data)
            {
                m_vec_data.reserve(maxSize);
            }
        }

        void insert(size_t startPos, size_t size, T value)
        {
            if(!m_data)
            {
                m_vec_data.insert(m_vec_data.end(), size, value);
                m_currentLocation = m_vec_data.size();
                return;
            }
            else if(startPos + size < m_dataSize)
            {
                // We don't insert 0 here because we'll copy data later.
                // Adding this API is to compatible with vector insert.
                // for(size_t i = startPos; i < startPos + size; i++)
                // {
                //     m_data[i] = value;
                // }
                m_currentLocation += size;
            }
        }

        size_t size() const
        {
            return m_currentLocation;
        }

        size_t end() const
        {
            return m_currentLocation;
        }

        const uint8_t* data() const
        {
            if(!m_data)
            {
                return m_vec_data.data();
            }
            return (const uint8_t*)m_data;
        }

        uint8_t* rawdata()
        {
            if(!m_data)
            {
                T* ptr = m_vec_data.data();
                return ptr;
            }
            return (uint8_t*)m_data;
        }

        const T& operator[](unsigned int i) const
        {
            if(!m_data)
            {
                return m_vec_data[i];
            }
            return m_data[i];
        }

        T& operator[](unsigned int i)
        {
            if(!m_data)
            {
                return m_vec_data[i];
            }
            return m_data[i];
        }

    private:
        size_t         m_maxSize         = 0;
        size_t         m_currentLocation = 0;
        T*             m_data            = nullptr;
        size_t         m_dataSize        = 0;
        std::vector<T> m_vec_data;
    };

    class TENSILELITEHOST_EXPORT KernelArguments
    {
    public:
        KernelArguments(bool log = true);
        virtual ~KernelArguments();

        KernelArguments(KernelArguments const&)                = default;
        KernelArguments& operator=(KernelArguments const&)     = default;
        KernelArguments(KernelArguments&&) noexcept            = default;
        KernelArguments& operator=(KernelArguments&&) noexcept = default;

        void reserve(size_t bytes, size_t count);

        void append(std::string_view name, ConstantVariant const& value, rocisa::DataType type);

        void append(std::string_view name, float const value, rocisa::DataType type);

        template <typename T>
        void append(std::string_view name, T value);

        template <typename T>
        void appendAligned(std::string_view name, T value);

        void appendPadding(size_t bytes);

        template <typename T>
        void appendUnbound(std::string_view name);

        template <typename T>
        void appendCustomType(std::string_view name, T value, CustomArgType type);

        template <typename T>
        void bind(std::string_view name, T value);

        bool isFullyBound() const;

        void const* data() const;
        uint8_t* rawdata();
        size_t      size() const;

        friend std::ostream& operator<<(std::ostream& stream, const KernelArguments& t);
        friend class const_iterator;

        using ArgPair = std::pair<void const*, size_t>;
        class TENSILELITEHOST_EXPORT const_iterator
        {
        public:
            // iterator traits
            using iterator_category = std::forward_iterator_tag;
            using difference_type   = ArgPair;
            using value_type        = ArgPair;
            using pointer           = const ArgPair*;
            using reference         = const ArgPair&;

            const_iterator(KernelArguments const& args);
            const_iterator(KernelArguments const& args, std::string_view name);
            const_iterator(const const_iterator& other) = default;
            const_iterator& operator++();
            const_iterator  operator++(int);
            bool            operator==(const const_iterator& rhs) const;
            bool            operator!=(const const_iterator& rhs) const;
            ArgPair const&  operator*() const;
            ArgPair const* operator->() const;
            void            reset();
            template <typename T>
            operator T() const;

        private:
            void assignCurrentArg();

            std::vector<std::string>::const_iterator m_currentArg;
            KernelArguments const&                   m_args;
            ArgPair                                  m_value;
        };

        const_iterator begin() const;
        const_iterator end() const;

        void useExternalPointer(void* pointer, size_t size);

    private:
        enum
        {
            ArgOffset,
            ArgSize,
            ArgBound,
            ArgString,
            NumArgFields
        };
        using Arg = std::tuple<size_t, size_t, bool, std::string>;
        static_assert(std::tuple_size<Arg>::value == NumArgFields,
                      "Enum for fields of Arg tuple doesn't match size of tuple.");

        void alignTo(size_t alignment);

        template <typename T>
        void append(std::string_view name, T value, bool bound);

        template <typename T>
        std::string stringForValue(T value, bool bound);

        void appendRecord(std::string_view name, Arg info);

        template <typename T>
        void writeValue(size_t offset, T value);

        KernelArgumentsContainer<uint8_t> m_data;

        std::vector<std::string>             m_names;
        std::unordered_map<std::string, Arg> m_argRecords;
        std::unordered_map<std::string, int> m_argNameCounter;

        bool m_log;
    };

    TENSILELITEHOST_EXPORT KernelArguments::const_iterator begin(KernelArguments const&);
    TENSILELITEHOST_EXPORT KernelArguments::const_iterator end(KernelArguments const&);

    inline void KernelArguments::append(std::string_view       name,
                                        ConstantVariant const& value,
                                        rocisa::DataType       type)
    {
        if(name == "alpha" || name == "beta")
        {
            // If type is NOT one of the standard 32/64-bit or Complex types, 
            // it must be a small type (Half, BF16, Int8, Float8, BF8, etc.) 
            // that causes misalignment. We promote these to 32-bit.
            bool isStandardType = (type == rocisa::DataType::Float || 
                                   type == rocisa::DataType::Double ||
                                   type == rocisa::DataType::Int32 ||
                                   type == rocisa::DataType::ComplexFloat ||
                                   type == rocisa::DataType::ComplexDouble);

            if (!isStandardType) 
            {
                if(type == rocisa::DataType::Int8)
                {
                    // Promote 8-bit int to 32-bit Int
                    return append(name, value, rocisa::DataType::Int32);
                }
                else
                {
                    // Promote all small floats (Half, BF16, FP8, BF8, etc.) to 32-bit Float
                    return append(name, value, rocisa::DataType::Float);
                }
            }
        }
        // =================================================================================

        switch(type)
        {
        case rocisa::DataType::Float:
        {
            if(auto* val = std::get_if<float>(&value))
                return append<float>(name, *val, true);
            if(auto* val = std::get_if<double>(&value))
                return append<float>(name, static_cast<float>(*val), true);
            if(auto* val = std::get_if<int32_t>(&value))
                return append<float>(name, static_cast<float>(*val), true);
            if(auto* val = std::get_if<Half>(&value))
                return append<float>(name, static_cast<float>(*val), true);
            if(auto* val = std::get_if<BFloat16>(&value))
                return append<float>(name, static_cast<float>(*val), true);

            // Complex -> Real
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<float>(name, val->real(), true);
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<float>(name, static_cast<float>(val->real()), true);

            throw std::runtime_error(
                "Type mismatch: variant expected Float but holds unsupported type.");
        }
        case rocisa::DataType::Double:
        {
            if(auto* val = std::get_if<double>(&value))
                return append<double>(name, *val, true);
            if(auto* val = std::get_if<float>(&value))
                return append<double>(name, static_cast<double>(*val), true);
            if(auto* val = std::get_if<int32_t>(&value))
                return append<double>(name, static_cast<double>(*val), true);

            // Complex -> Real
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<double>(name, val->real(), true);
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<double>(name, static_cast<double>(val->real()), true);

            throw std::runtime_error(
                "Type mismatch: variant expected Double but holds unsupported type.");
        }
        case rocisa::DataType::Half:
        {
            if(auto* val = std::get_if<Half>(&value))
                return append<Half>(name, *val, true);
            if(auto* val = std::get_if<float>(&value))
                return append<Half>(name, static_cast<Half>(*val), true);
            if(auto* val = std::get_if<double>(&value))
                return append<Half>(name, static_cast<Half>(*val), true);

            // Complex -> Real
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<Half>(name, static_cast<Half>(val->real()), true);
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<Half>(name, static_cast<Half>(val->real()), true);

            throw std::runtime_error(
                "Type mismatch: variant expected Half but holds unsupported type.");
        }
        case rocisa::DataType::Int32:
        {
            if(auto* val = std::get_if<int32_t>(&value))
                return append<int32_t>(name, *val, true);
            if(auto* val = std::get_if<int8_t>(&value))
                return append<int32_t>(name, static_cast<int32_t>(*val), true);
            if(auto* val = std::get_if<float>(&value))
                return append<int32_t>(name, static_cast<int32_t>(*val), true);
            if(auto* val = std::get_if<double>(&value))
                return append<int32_t>(name, static_cast<int32_t>(*val), true);

            // Complex -> Real
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<int32_t>(name, static_cast<int32_t>(val->real()), true);
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<int32_t>(name, static_cast<int32_t>(val->real()), true);

            throw std::runtime_error(
                "Type mismatch: variant expected Int32 but holds unsupported type.");
        }
        case rocisa::DataType::BFloat16:
        {
            if(auto* val = std::get_if<BFloat16>(&value))
                return append<BFloat16>(name, *val, true);
            if(auto* val = std::get_if<float>(&value))
                return append<BFloat16>(name, static_cast<BFloat16>(*val), true);
            if(auto* val = std::get_if<double>(&value))
                return append<BFloat16>(name, static_cast<BFloat16>(*val), true);

            // Complex -> Real
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<BFloat16>(name, static_cast<BFloat16>(val->real()), true);
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<BFloat16>(name, static_cast<BFloat16>(val->real()), true);

            throw std::runtime_error(
                "Type mismatch: variant expected BFloat16 but holds unsupported type.");
        }
        case rocisa::DataType::Int8:
        {
            if(auto* val = std::get_if<int8_t>(&value))
                return append<int8_t>(name, *val, true);
            if(auto* val = std::get_if<int32_t>(&value))
                return append<int8_t>(name, static_cast<int8_t>(*val), true);
            if(auto* val = std::get_if<float>(&value))
                return append<int8_t>(name, static_cast<int8_t>(*val), true);
            if(auto* val = std::get_if<double>(&value))
                return append<int8_t>(name, static_cast<int8_t>(*val), true);

            // Complex -> Real
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<int8_t>(name, static_cast<int8_t>(val->real()), true);
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<int8_t>(name, static_cast<int8_t>(val->real()), true);

            throw std::runtime_error(
                "Type mismatch: variant expected Int8 but holds unsupported type.");
        }
        case rocisa::DataType::ComplexFloat:
        {
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<std::complex<float>>(name, *val, true);
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<std::complex<float>>(
                    name, static_cast<std::complex<float>>(*val), true);
            if(auto* val = std::get_if<float>(&value))
                return append<std::complex<float>>(
                    name, std::complex<float>(*val, 0.0f), true);
            if(auto* val = std::get_if<double>(&value))
                return append<std::complex<float>>(
                    name, std::complex<float>(static_cast<float>(*val), 0.0f), true);

            throw std::runtime_error(
                "Type mismatch: variant expected ComplexFloat but holds unsupported type.");
        }
        case rocisa::DataType::ComplexDouble:
        {
            if(auto* val = std::get_if<std::complex<double>>(&value))
                return append<std::complex<double>>(name, *val, true);
            if(auto* val = std::get_if<std::complex<float>>(&value))
                return append<std::complex<double>>(
                    name, static_cast<std::complex<double>>(*val), true);
            if(auto* val = std::get_if<double>(&value))
                return append<std::complex<double>>(
                    name, std::complex<double>(*val, 0.0), true);
            if(auto* val = std::get_if<float>(&value))
                return append<std::complex<double>>(
                    name, std::complex<double>(static_cast<double>(*val), 0.0), true);

            throw std::runtime_error(
                "Type mismatch: variant expected ComplexDouble but holds unsupported type.");
        }
        default:
            // Fallback for new types (Float8, etc.) if not covered above, though they should be caught by the alpha/beta check.
            throw std::runtime_error("Unsupported ConstantVariant append type.");
        }
    }

    inline void
        KernelArguments::append(std::string_view name, float const value, rocisa::DataType type)
    {
        if(name == "alpha" || name == "beta")
        {
            bool isStandardType = (type == rocisa::DataType::Float || 
                                   type == rocisa::DataType::Double ||
                                   type == rocisa::DataType::Int32 ||
                                   type == rocisa::DataType::ComplexFloat ||
                                   type == rocisa::DataType::ComplexDouble);

            if (!isStandardType)
            {
                if(type == rocisa::DataType::Int8)
                {
                    return append<int32_t>(name, static_cast<int32_t>(value), true);
                }
                else
                {
                    return append<float>(name, value, true);
                }
            }
        }
        
        switch(type)
        {
        case rocisa::DataType::Float:
            return append<float>(name, value, true);
        case rocisa::DataType::Double:
            return append<double>(name, (double const)value, true);
        case rocisa::DataType::Half:
            return append<Half>(name, (Half const)value, true);
        case rocisa::DataType::Int32:
            return append<int32_t>(name, (int32_t const)value, true);
        case rocisa::DataType::BFloat16:
            return append<BFloat16>(name, (BFloat16 const)value, true);
        case rocisa::DataType::Int8:
            return append<int8_t>(name, (int8_t const)value, true);
        case rocisa::DataType::ComplexFloat:
            return append<std::complex<float>>(name, (std::complex<float> const)value, true);
        case rocisa::DataType::ComplexDouble:
            return append<std::complex<double>>(name, (std::complex<double> const)value, true);
        default:
            throw std::runtime_error("Unsupported ConstantVariant append type.");
        }
    }

    template <typename T>
    inline void KernelArguments::append(std::string_view name, T value)
    {
        append(name, value, true);
    }

    template <typename T>
    inline void KernelArguments::appendUnbound(std::string_view name)
    {
        append(name, static_cast<T>(0), false);
    }

    template <typename T>
    inline void KernelArguments::appendCustomType(std::string_view name, T value, CustomArgType type)
    {
        switch(type)
        {
        case CustomArgType::int8:
            return append(name, static_cast<int8_t>(value));
        case CustomArgType::uint8:
            return append(name, static_cast<uint8_t>(value));
        case CustomArgType::int16:
            return append(name, static_cast<int16_t>(value));
        case CustomArgType::uint16:
            return append(name, static_cast<uint16_t>(value));
        case CustomArgType::int32:
            return append(name, static_cast<int32_t>(value));
        case CustomArgType::uint32:
            return append(name, static_cast<uint32_t>(value));
        case CustomArgType::int64:
            return append(name, static_cast<int64_t>(value));
        case CustomArgType::uint64:
            return append(name, static_cast<uint64_t>(value));
        // case CustomArgType::float4:
        //     return append(name, static_cast<float4>(value));
        // case CustomArgType::float6:
        //     return append(name, static_cast<float6>(value));
        case CustomArgType::float8:
            return append(name, static_cast<Float8>(value));
        case CustomArgType::bfloat8:
            return append(name, static_cast<BFloat8>(value));
        case CustomArgType::float16:
            return append(name, static_cast<Half>(value));
        case CustomArgType::bfloat16:
            return append(name, static_cast<BFloat16>(value));
        case CustomArgType::float32:
            return append(name, static_cast<float>(value));
        case CustomArgType::tfloat32:
            return append(name, static_cast<XFloat32>(value));
        case CustomArgType::float64:
            return append(name, static_cast<double>(value));
        case CustomArgType::boolean:
            return append(name, static_cast<bool>(value));
        // case CustomArgType::address:
        //     return append(name, static_cast<void*>(value));
        case CustomArgType::float4:
        case CustomArgType::float6:
        case CustomArgType::address:
        case CustomArgType::CustomArgType_Count:
            throw std::runtime_error("Unsupported CustomArgType append type.");
        }
    }

    template <>
    inline void KernelArguments::appendCustomType<std::complex<float>>(std::string_view name, std::complex<float> value, CustomArgType type)
    {
        // Use real part if user requests cast from complex
        appendCustomType(name, value.real(), type);
    }

    template <>
    inline void KernelArguments::appendCustomType<std::complex<double>>(std::string_view name, std::complex<double> value, CustomArgType type)
    {
        // Use real part if user requests cast from complex
        appendCustomType(name, value.real(), type);
    }

    template <>
    inline void KernelArguments::appendCustomType<Int8x4>(std::string_view name, Int8x4 value, CustomArgType type)
    {
        // Use first value for conversion for now
        appendCustomType(name, value.a, type);
    }

    template <>
    inline void KernelArguments::appendCustomType<BFloat16>(std::string_view name, BFloat16 value, CustomArgType type)
    {
        // Convert to float first to facilitate other conversions
        appendCustomType(name, static_cast<float>(value), type);
    }

#ifndef _WIN32
    template <>
    inline void KernelArguments::appendCustomType<Float6x32>(std::string_view name, Float6x32 value, CustomArgType type)
    {
        // Use first packed element for scalar custom argument conversion.
        appendCustomType(name, value.getElement(0), type);
    }
    template <>
    inline void KernelArguments::appendCustomType<BFloat6x32>(std::string_view name, BFloat6x32 value, CustomArgType type)
    {
        // Use first packed element for scalar custom argument conversion.
        appendCustomType(name, value.getElement(0), type);
    }
    template <>
    inline void KernelArguments::appendCustomType<Float4x2>(std::string_view name, Float4x2 value, CustomArgType type)
    {
        // Use first packed element for scalar custom argument conversion.
        appendCustomType(name, value.getElement(0), type);
    }
#endif // !_WIN32

    template <>
    inline void KernelArguments::appendCustomType<E8>(std::string_view name, E8 value, CustomArgType type)
    {
        // E8 is a scale exponent; convert through float for downstream casts.
        appendCustomType(name, static_cast<float>(value), type);
    }

    template <>
    inline void KernelArguments::appendCustomType<ConstantVariant>(std::string_view name, ConstantVariant value, CustomArgType type)
    {
        // Read variant with type used to set it, and call template function to convert to target type
        auto visitor = [this, &name, &type](auto&& arg) {
            appendCustomType(name, arg, type);
        };
        std::visit(visitor, value);
    }

    

    template <typename T>
    inline void KernelArguments::bind(std::string_view name, T value)
    {
        if(!m_log)
        {
            throw std::runtime_error("Binding is not supported without logging.");
        }

        std::string const key(name);
        auto              it = m_argRecords.find(key);
        if(it == m_argRecords.end())
        {
            throw std::runtime_error("Attempt to bind unknown argument " + key);
        }

        auto& record = it->second;

        if(std::get<ArgBound>(record))
        {
            throw std::runtime_error("Attempt to bind already bound argument " + key);
        }

        if(sizeof(T) != std::get<ArgSize>(record))
        {
            throw std::runtime_error("Size mismatch in binding argument " + key);
        }

        size_t offset = std::get<ArgOffset>(record);

        if(offset % alignof(T) != 0)
        {
            throw std::runtime_error("Alignment error in argument " + key + ": type mismatch?");
        }

        writeValue(offset, value);

        std::get<ArgString>(record) = stringForValue(value, true);
        std::get<ArgBound>(record)  = true;
    }

    template <typename T>
    inline std::string KernelArguments::stringForValue(T value, bool bound)
    {
        if(!m_log)
            return "";

        if(!bound)
            return "<unbound>";

        using castType = std::conditional_t<std::is_pointer<T>::value, void const*, T>;

        std::ostringstream msg;
        msg << static_cast<castType>(value);
        return msg.str();
    }

    template <typename T>
    void KernelArguments::appendAligned(std::string_view name, T value)
    {
        alignTo(alignof(T));
        append(name, value, true);
    }

    inline void KernelArguments::appendPadding(size_t bytes)
    {
        m_data.insert(m_data.end(), bytes, 0);
    }

    template <typename T>
    inline void KernelArguments::append(std::string_view name, T value, bool bound)
    {
        size_t offset = m_data.size();
        size_t size   = sizeof(T);

        if(m_log)
        {
            std::string valueString = stringForValue(value, bound);
            appendRecord(name, Arg(offset, size, bound, std::move(valueString)));
        }

        m_data.insert(m_data.end(), sizeof(value), 0);
        writeValue(offset, value);
    }

    template <typename T>
    inline void KernelArguments::writeValue(size_t offset, T value)
    {
        if(offset + sizeof(T) > m_data.size())
        {
            throw std::runtime_error("Value exceeds allocated bounds.");
        }

        std::memcpy(&m_data[offset], &value, sizeof(T));
    }

    inline void KernelArguments::alignTo(size_t alignment)
    {
        size_t extraElements = m_data.size() % alignment;
        size_t padding       = (alignment - extraElements) % alignment;

        m_data.insert(m_data.end(), padding, 0);
    }

    inline void KernelArguments::appendRecord(std::string_view name, KernelArguments::Arg record)
    {
        std::string key(name);
        auto        it = m_argRecords.find(key);
        if(it != m_argRecords.end())
        {
            std::string name2   = key + "_" + std::to_string(m_argNameCounter[key]);
            m_argRecords[name2] = std::move(record);
            m_names.push_back(std::move(name2));
            m_argNameCounter[key]++;
            return;
        }
        m_argNameCounter[key] = 1;
        m_argRecords[key]     = std::move(record);
        m_names.push_back(std::move(key));
    }

    template <typename T>
    KernelArguments::const_iterator::operator T() const
    {
        if(sizeof(T) != m_value.second)
        {
            throw std::bad_cast();
        }
        return *reinterpret_cast<T*>(const_cast<void*>(m_value.first));
    }

    class KernelArgumentsCounter
    {
    public:
        KernelArgumentsCounter() {}
        ~KernelArgumentsCounter() {}

        // Dummy function
        void reserve(size_t bytes, size_t count) {}

        inline void
            append(std::string_view name, ConstantVariant const& value, rocisa::DataType type)
        {
            if(name == "alpha" || name == "beta")
            {
                bool isStandardType = (type == rocisa::DataType::Float || 
                                       type == rocisa::DataType::Double ||
                                       type == rocisa::DataType::Int32 ||
                                       type == rocisa::DataType::ComplexFloat ||
                                       type == rocisa::DataType::ComplexDouble);

                if (!isStandardType)
                {
                    if(type == rocisa::DataType::Int8)
                    {
                        return append(name, value, rocisa::DataType::Int32);
                    }
                    else
                    {
                        return append(name, value, rocisa::DataType::Float);
                    }
                }
            }

            switch(type)
            {
            case rocisa::DataType::Float:
                if(auto* v = std::get_if<float>(&value)) return append<float>(name, *v);
                if(auto* v = std::get_if<double>(&value)) return append<float>(name, static_cast<float>(*v));
                if(auto* v = std::get_if<int32_t>(&value)) return append<float>(name, static_cast<float>(*v));
                if(auto* v = std::get_if<Half>(&value)) return append<float>(name, static_cast<float>(*v));
                if(auto* v = std::get_if<BFloat16>(&value)) return append<float>(name, static_cast<float>(*v));
                if(auto* v = std::get_if<std::complex<float>>(&value)) return append<float>(name, v->real());
                if(auto* v = std::get_if<std::complex<double>>(&value)) return append<float>(name, static_cast<float>(v->real()));
                return;

            case rocisa::DataType::Double:
                if(auto* v = std::get_if<double>(&value)) return append<double>(name, *v);
                if(auto* v = std::get_if<float>(&value)) return append<double>(name, static_cast<double>(*v));
                if(auto* v = std::get_if<std::complex<double>>(&value)) return append<double>(name, v->real());
                return;

            case rocisa::DataType::Half:
                if(auto* v = std::get_if<Half>(&value)) return append<Half>(name, *v);
                if(auto* v = std::get_if<float>(&value)) return append<Half>(name, static_cast<Half>(*v));
                return;

            case rocisa::DataType::Int32:
                if(auto* v = std::get_if<int32_t>(&value)) return append<int32_t>(name, *v);
                return;

            case rocisa::DataType::BFloat16:
                if(auto* v = std::get_if<BFloat16>(&value)) return append<BFloat16>(name, *v);
                if(auto* v = std::get_if<float>(&value)) return append<BFloat16>(name, static_cast<BFloat16>(*v));
                return;

            case rocisa::DataType::Int8:
                if(auto* v = std::get_if<int8_t>(&value)) return append<int8_t>(name, *v);
                return;

            case rocisa::DataType::ComplexFloat:
                return append<std::complex<float>>(name, std::complex<float>{0,0});
            case rocisa::DataType::ComplexDouble:
                return append<std::complex<double>>(name, std::complex<double>{0,0});

            default:
                throw std::runtime_error("Unsupported ConstantVariant append type in Counter.");
            }
        }

        inline void append(std::string_view name, float const value, rocisa::DataType type)
        {
            if(name == "alpha" || name == "beta")
            {
                bool isStandardType = (type == rocisa::DataType::Float || 
                                       type == rocisa::DataType::Double ||
                                       type == rocisa::DataType::Int32 ||
                                       type == rocisa::DataType::ComplexFloat ||
                                       type == rocisa::DataType::ComplexDouble);

                if (!isStandardType)
                {
                    if(type == rocisa::DataType::Int8)
                    {
                        return append<int32_t>(name, static_cast<int32_t>(value));
                    }
                    else
                    {
                        return append<float>(name, value);
                    }
                }
            }

            switch(type)
            {
            case rocisa::DataType::Float:
                return append<float>(name, value);
            case rocisa::DataType::Double:
                return append<double>(name, (double const)value);
            case rocisa::DataType::Half:
                return append<Half>(name, (Half const)value);
            case rocisa::DataType::Int32:
                return append<int32_t>(name, (int32_t const)value);
            case rocisa::DataType::BFloat16:
                return append<BFloat16>(name, (BFloat16 const)value);
            case rocisa::DataType::Int8:
                return append<int8_t>(name, (int8_t const)value);
            default:
                throw std::runtime_error("Unsupported ConstantVariant append type.");
            }
        }

        template <typename T>
        inline void append(std::string_view name, T value)
        {
            counter += sizeof(value);
        }

        void alignTo(size_t alignment)
        {
            size_t extraElements = counter % alignment;
            size_t padding       = (alignment - extraElements) % alignment;
            counter += padding;
        }

        template <typename T>
        inline void appendAligned(std::string_view name, T value)
        {
            alignTo(alignof(T));
            append(name, value);
        }

        template <typename T>
        inline void appendUnbound(std::string_view name)
        {
            append(name, static_cast<T>(0));
        }

        const size_t size() const
        {
            return counter;
        }

    private:
        size_t counter = 0;
    };
} // namespace TensileLite
