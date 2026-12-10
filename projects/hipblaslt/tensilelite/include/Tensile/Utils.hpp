/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.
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
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <tensilelitehost/export.h>

namespace TensileLite
{

    // Type wrapper that can be copied or assigned to in a threadsafe manner. Value cannot be modified
    // Intended for using value semantics with non-trivially copyable data
    // load() takes no lock: each value is published once through an atomic
    // pointer and kept until destruction, since a reader may still be copying
    // it. Assigning the current value again publishes nothing, and assigning
    // one held before republishes its copy. Each distinct value assigned stays
    // allocated, so use it only for values drawn from a small set.
    template <typename T>
    class ThreadSafeValue
    {
    private:
        mutable std::mutex              m_access;
        std::vector<std::unique_ptr<T>> m_values;
        std::atomic<T const*>           m_current{nullptr};

    public:
        ThreadSafeValue() {}

        ThreadSafeValue(const ThreadSafeValue<T>& other)
        {
            *this = other.load();
        }

        ThreadSafeValue(const T& other)
        {
            *this = other;
        }

        ThreadSafeValue<T>& operator=(const ThreadSafeValue<T>& other)
        {
            if(this != &other)
                *this = other.load();

            return *this;
        }

        ThreadSafeValue<T>& operator=(const T& other)
        {
            // Stored values live until destruction, so this read needs no lock.
            if(T const* current = m_current.load(std::memory_order_acquire);
               current && *current == other)
                return *this;

            std::lock_guard<std::mutex> lock(m_access);
            T const*                    current = m_current.load(std::memory_order_relaxed);
            if(current && *current == other)
                return *this;
            for(auto const& value : m_values)
                if(*value == other)
                {
                    m_current.store(value.get(), std::memory_order_release);
                    return *this;
                }
            m_values.push_back(std::make_unique<T>(other));
            m_current.store(m_values.back().get(), std::memory_order_release);

            return *this;
        }

        T load() const
        {
            T const* current = m_current.load(std::memory_order_acquire);
            return current ? *current : T();
        }

        T operator*() const
        {
            return load();
        }

        ~ThreadSafeValue() = default;
    };

    /**
 * \ingroup Tensile
 * \addtogroup Utilities
 * @{
 */

    template <typename T>
    T CeilDivide(T num, T den)
    {
        return (num + (den - 1)) / den;
    }

    template <typename T>
    T RoundUpToMultiple(T val, T den)
    {
        return CeilDivide(val, den) * den;
    }

    template <typename T, typename = typename std::enable_if<std::is_integral<T>::value>>
    T IsPrime(T val)
    {
        if(val < 2)
            return false;
        if(val < 4)
            return true;

        T end = sqrt(val);

        for(T i = 2; i <= end; i++)
            if(val % i == 0)
                return false;
        return true;
    }

    template <typename T, typename = typename std::enable_if<std::is_integral<T>::value>>
    T NextPrime(T val)
    {
        if(val < 2)
            return 2;
        while(!IsPrime(val))
            val++;
        return val;
    }

    template <typename Container, typename Joiner>
    void streamJoin(std::ostream& stream, Container const& c, Joiner const& j)
    {
        bool first = true;
        for(auto const& item : c)
        {
            if(!first)
                stream << j;
            stream << item;
            first = false;
        }
    }

    template <typename T, size_t N>
    inline std::ostream& operator<<(std::ostream& stream, std::array<T, N> const& array)
    {
        streamJoin(stream, array, ", ");
        return stream;
    }

    template <typename T>
    inline std::ostream& operator<<(std::ostream& stream, std::vector<T> const& array)
    {
        streamJoin(stream, array, ", ");
        return stream;
    }

    template <bool useFixed = false, typename T>
    inline std::ostream& stream_write(std::ostream& stream, T&& val)
    {
        using D = std::decay_t<T>;
        if constexpr(useFixed && (std::is_same_v<D, double> || std::is_same_v<D, float>)) {
            bool isInt = std::trunc(val) == val;
            int precision = stream.precision();
            if (isInt)
                stream.precision(0);
            stream << std::forward<T>(val);
            if (isInt)
                stream.precision(precision);
            return stream;
        } else {
            return stream << std::forward<T>(val);
        }
    }

    template <bool useFixed = false, typename T, typename... Ts>
    inline std::ostream& stream_write(std::ostream& stream, T&& val, Ts&&... vals)
    {
        return stream_write<useFixed>(stream_write<useFixed>(stream, std::forward<T>(val)), std::forward<Ts>(vals)...);
    }

    template <bool useFixed = false, typename... Ts>
    inline std::string concatenate(Ts&&... vals)
    {
        std::ostringstream msg;
        if constexpr(useFixed)
            msg.setf(std::ios::fixed);
        stream_write<useFixed>(msg, std::forward<Ts>(vals)...);
        if constexpr(useFixed)
            msg.unsetf(std::ios::fixed);
        return msg.str();
    }

    template <bool T_Enable, typename... Ts>
    inline std::string concatenate_if(Ts&&... vals)
    {
        if(!T_Enable)
            return "";

        return concatenate(std::forward<Ts>(vals)...);
    }

    inline size_t multiplyElementSize(size_t element, float elementSize)
    {
        if (elementSize >= 1.0f)
        {
            return element * size_t(elementSize);
        }
        else if (elementSize == 0.5)
        {
            return element >> 1;
        } else if (elementSize == 0.75)
        {
            return (element * 3) >> 2;
        }

        throw std::runtime_error("Unsupported elementSize");
    }

    inline size_t divideElementSize(size_t element, float elementSize)
    {
        if (elementSize >= 1.0f)
        {
            return element / size_t(elementSize);
        }
        else if (elementSize == 0.5)
        {
            return element << 1;
        } else if (elementSize == 0.75)
        {
            return (element << 2 ) / 3;
        }

        throw std::runtime_error("Unsupported elementSize");
    }

    class StreamRead
    {
    public:
        StreamRead(std::string const& value, bool except = true);
        ~StreamRead();

        bool read(std::istream& stream);

    private:
        // Held by value: callers pass a string literal, so a reference would be left
        // pointing at a temporary that is gone before read() runs.
        std::string m_value;
        bool        m_except;
        bool        m_success = false;
    };

    // inline std::istream & operator>>(std::istream & stream, StreamRead & value);
    inline std::istream& operator>>(std::istream& stream, StreamRead& value)
    {
        value.read(stream);
        return stream;
    }

    struct BitFieldGenerator
    {
        constexpr static uint32_t maxBitFieldWidth = 64;

        // Get the minimum width of the given maxVal in bits.
        constexpr static uint64_t ElementWidth(uint64_t maxVal)
        {
            return maxVal ? 1 + ElementWidth(maxVal >> 1) : 0;
        }

        // Get the bit mask for the element size in bits.
        constexpr static uint64_t BitMask(uint64_t elementWidth)
        {
            if(elementWidth == 1)
                return (uint64_t)0x1;
            return (BitMask(elementWidth - 1) << 1) | (uint64_t)0x1;
        }

        // Generate a 64 bit field containing val0 in the LSB, occupying the first
        // elementWidth bits.
        constexpr static uint32_t GenerateBitField(uint64_t elementWidth, uint64_t val0)
        {
            uint64_t mask = BitMask(elementWidth);
            return mask & val0;
        }

        // Generate a 64 bit field containing val0... valN in order starting from LSB, each
        // value occupying elementWidth bits of the field.
        template <typename... ArgsT>
        constexpr static uint64_t
            GenerateBitField(uint64_t elementWidth, uint64_t val0, ArgsT... valN)
        {
            uint64_t mask = BitMask(elementWidth);
            return (GenerateBitField(elementWidth, valN...) << elementWidth) | (mask & val0);
        }
    };

    TENSILELITEHOST_EXPORT std::vector<std::string> generateArgNameList(size_t length, const char* name = "");

    TENSILELITEHOST_EXPORT size_t greekToIndex(std::string name);
    /**
 * @}
 */
    /// Where the last '_'-separated part of `head` starts, when that part is
    /// `tag` followed by decimal digits (hex digits and '-' for `hex`): a
    /// CU-count or chip-ID part of a library file prefix. npos otherwise.
    inline size_t libraryTagPart(std::string const& head, std::string const& tag, bool hex)
    {
        auto const pos = head.rfind('_');
        if(pos == std::string::npos)
            return pos;
        auto const part = head.substr(pos + 1);
        if(part.size() <= tag.size() || part.compare(0, tag.size(), tag) != 0)
            return std::string::npos;
        for(size_t i = tag.size(); i < part.size(); i++)
        {
            unsigned char const c = part[i];
            if(!(hex ? (std::isxdigit(c) || c == '-') : std::isdigit(c)))
                return std::string::npos;
        }
        return pos;
    }

    /// `filePrefix` without the CU-count and chip-ID parts the library build puts
    /// before the architecture: library files with equal keys hold the same
    /// problem type for the same architecture.
    inline std::string libraryProblemTypeKey(std::string const& filePrefix)
    {
        auto const archPos = filePrefix.rfind('_');
        if(archPos == std::string::npos)
            return filePrefix;

        std::string head = filePrefix.substr(0, archPos);
        if(auto const id = libraryTagPart(head, "ID", true); id != std::string::npos)
            head.resize(id);
        if(auto const cu = libraryTagPart(head, "CU", false); cu != std::string::npos)
            head.resize(cu);
        return head + filePrefix.substr(archPos);
    }

    /// `filePrefix` without its CU-count part, keeping a chip-ID part after it:
    /// the file of the same problem type that devices of other CU counts load.
    /// `filePrefix` itself when it has no CU-count part.
    inline std::string libraryWithoutCuCount(std::string const& filePrefix)
    {
        auto const archPos = filePrefix.rfind('_');
        if(archPos == std::string::npos)
            return filePrefix;

        std::string head = filePrefix.substr(0, archPos);
        std::string chip;
        if(auto const id = libraryTagPart(head, "ID", true); id != std::string::npos)
        {
            chip = head.substr(id);
            head.resize(id);
        }
        auto const cu = libraryTagPart(head, "CU", false);
        if(cu == std::string::npos)
            return filePrefix;
        head.resize(cu);
        return head + chip + filePrefix.substr(archPos);
    }

} // namespace TensileLite

/**
 * \addtogroup Utilities
 * @{
 */
#define TENSILE_STR_(x) #x
#define TENSILE_STR(x) TENSILE_STR_(x)
#define TENSILE_LINENO TENSILE_STR(__LINE__)
#define TENSILE_LINEINFO __FILE__ ":" TENSILE_LINENO

#define TENSILE_ASSERT_EXC(exp)                                               \
    do                                                                        \
    {                                                                         \
        if(!(exp))                                                            \
        {                                                                     \
            throw std::runtime_error("Error in " TENSILE_LINEINFO ": " #exp); \
        }                                                                     \
    } while(false)

/**
 * @}
 */

