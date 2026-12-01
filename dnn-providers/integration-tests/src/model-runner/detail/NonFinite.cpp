// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/NonFinite.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_integration_tests::model_runner::detail
{
namespace
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;

enum class Kind
{
    Finite,
    Nan,
    PositiveInfinity,
    NegativeInfinity,
    Unwritten
};

constexpr std::uint32_t UNWRITTEN_FLOAT = 0x7fe5a5a5U;
constexpr std::uint64_t UNWRITTEN_DOUBLE = 0x7ffca5a5a5a5a5a5ULL;
constexpr std::uint16_t UNWRITTEN_HALF = 0x7e5aU;
constexpr std::uint16_t UNWRITTEN_BFLOAT16 = 0x7fe5U;

std::size_t elementBytes(DataType type)
{
    switch(type)
    {
    case DataType::FLOAT:
        return 4;
    case DataType::DOUBLE:
        return 8;
    case DataType::HALF:
    case DataType::BFLOAT16:
        return 2;
    default:
        throw std::invalid_argument("data type " + std::to_string(static_cast<int>(type))
                                    + " holds no NaN");
    }
}

// Exponent mask and mantissa mask of a 16-bit format.
struct Bits16
{
    std::uint16_t exponent;
    std::uint16_t mantissa;
};

Bits16 bits16(DataType type)
{
    return type == DataType::HALF ? Bits16{0x7c00U, 0x03ffU} : Bits16{0x7f80U, 0x007fU};
}

template <typename F>
Kind kindOfFloating(F value)
{
    if(std::isnan(value))
    {
        return Kind::Nan;
    }
    if(std::isinf(value))
    {
        return value > 0 ? Kind::PositiveInfinity : Kind::NegativeInfinity;
    }
    return Kind::Finite;
}

const char* kindName(Kind kind)
{
    switch(kind)
    {
    case Kind::Nan:
        return "NaN";
    case Kind::PositiveInfinity:
        return "+inf";
    case Kind::NegativeInfinity:
        return "-inf";
    case Kind::Unwritten:
        return "unwritten";
    default:
        return "finite";
    }
}

Kind kindAt(const unsigned char* p, DataType type)
{
    if(type == DataType::FLOAT)
    {
        std::uint32_t bits = 0;
        std::memcpy(&bits, p, sizeof(bits));
        float value = 0;
        std::memcpy(&value, p, sizeof(value));
        return bits == UNWRITTEN_FLOAT ? Kind::Unwritten : kindOfFloating(value);
    }
    if(type == DataType::DOUBLE)
    {
        std::uint64_t bits = 0;
        std::memcpy(&bits, p, sizeof(bits));
        double value = 0;
        std::memcpy(&value, p, sizeof(value));
        return bits == UNWRITTEN_DOUBLE ? Kind::Unwritten : kindOfFloating(value);
    }
    std::uint16_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    if(value == (type == DataType::HALF ? UNWRITTEN_HALF : UNWRITTEN_BFLOAT16))
    {
        return Kind::Unwritten;
    }
    const Bits16 masks = bits16(type);
    if((value & masks.exponent) != masks.exponent)
    {
        return Kind::Finite;
    }
    if((value & masks.mantissa) != 0)
    {
        return Kind::Nan;
    }
    return (value & 0x8000U) != 0 ? Kind::NegativeInfinity : Kind::PositiveInfinity;
}

void writeAt(unsigned char* p, DataType type, Kind kind)
{
    if(kind == Kind::Unwritten)
    {
        if(type == DataType::FLOAT)
        {
            std::memcpy(p, &UNWRITTEN_FLOAT, sizeof(UNWRITTEN_FLOAT));
        }
        else if(type == DataType::DOUBLE)
        {
            std::memcpy(p, &UNWRITTEN_DOUBLE, sizeof(UNWRITTEN_DOUBLE));
        }
        else
        {
            const std::uint16_t bits = type == DataType::HALF ? UNWRITTEN_HALF : UNWRITTEN_BFLOAT16;
            std::memcpy(p, &bits, sizeof(bits));
        }
        return;
    }
    if(type == DataType::FLOAT || type == DataType::DOUBLE)
    {
        double value = 0.0;
        if(kind == Kind::Nan)
        {
            value = std::numeric_limits<double>::quiet_NaN();
        }
        else if(kind == Kind::PositiveInfinity)
        {
            value = std::numeric_limits<double>::infinity();
        }
        else if(kind == Kind::NegativeInfinity)
        {
            value = -std::numeric_limits<double>::infinity();
        }
        if(type == DataType::FLOAT)
        {
            const auto single = static_cast<float>(value);
            std::memcpy(p, &single, sizeof(single));
        }
        else
        {
            std::memcpy(p, &value, sizeof(value));
        }
        return;
    }
    const Bits16 masks = bits16(type);
    std::uint16_t value = 0;
    if(kind == Kind::Nan)
    {
        value = static_cast<std::uint16_t>(masks.exponent | ((masks.mantissa + 1U) >> 1U));
    }
    else if(kind == Kind::PositiveInfinity)
    {
        value = masks.exponent;
    }
    else if(kind == Kind::NegativeInfinity)
    {
        value = static_cast<std::uint16_t>(masks.exponent | 0x8000U);
    }
    std::memcpy(p, &value, sizeof(value));
}

} // namespace

bool holdsNonFinite(DataType type)
{
    return type == DataType::FLOAT || type == DataType::DOUBLE || type == DataType::HALF
           || type == DataType::BFLOAT16;
}

std::size_t injectNonFinite(hipdnn_data_sdk::utilities::ITensor& tensor,
                            DataType type,
                            SplitMix64& rng,
                            SplitMix64* oneElementRng)
{
    const std::size_t bytes = elementBytes(type);
    const std::vector<int64_t>& dims = tensor.dims();
    const std::vector<int64_t>& strides = tensor.strides();
    std::int64_t elements = 1;
    for(const int64_t d : dims)
    {
        if(d <= 0)
        {
            return 0;
        }
        elements *= d;
    }
    if(elements == 1 && oneElementRng != nullptr)
    {
        const auto kind = static_cast<Kind>(1 + oneElementRng->below(3));
        writeAt(static_cast<unsigned char*>(tensor.rawHostData()), type, kind);
        tensor.markHostModified();
        return 1;
    }
    if(elements < 2)
    {
        return 0;
    }
    auto* data = static_cast<unsigned char*>(tensor.rawHostData());
    const std::size_t writes = 1 + static_cast<std::size_t>(rng.below(3));
    for(std::size_t w = 0; w < writes; ++w)
    {
        std::int64_t offset = 0;
        for(std::size_t d = 0; d < dims.size(); ++d)
        {
            offset += static_cast<std::int64_t>(rng.below(static_cast<std::uint64_t>(dims[d])))
                      * strides[d];
        }
        const auto kind = static_cast<Kind>(1 + rng.below(3));
        writeAt(data + static_cast<std::size_t>(offset) * bytes, type, kind);
    }
    tensor.markHostModified();
    return writes;
}

void fillUnwrittenMarker(hipdnn_data_sdk::utilities::ITensor& tensor, DataType type)
{
    const std::size_t bytes = elementBytes(type);
    std::vector<unsigned char> data(tensor.elementSpace() * bytes);
    for(std::size_t e = 0; e < tensor.elementSpace(); ++e)
    {
        writeAt(data.data() + e * bytes, type, Kind::Unwritten);
    }
    tensor.fillWithData(data.data(), data.size());
}

NonFiniteMatch zeroMatchingNonFinite(hipdnn_data_sdk::utilities::ITensor& engine,
                                     hipdnn_data_sdk::utilities::ITensor& reference,
                                     DataType type)
{
    const std::size_t bytes = elementBytes(type);
    if(engine.elementSpace() != reference.elementSpace() || engine.elementSize() != bytes
       || reference.elementSize() != bytes)
    {
        throw std::invalid_argument("engine and reference tensors differ in layout or type");
    }
    auto* a = static_cast<unsigned char*>(engine.rawHostData());
    auto* b = static_cast<unsigned char*>(reference.rawHostData());
    NonFiniteMatch match;
    for(std::size_t e = 0; e < engine.elementSpace(); ++e)
    {
        const Kind kind = kindAt(a + e * bytes, type);
        const Kind expected = kindAt(b + e * bytes, type);
        if(kind == Kind::Finite && expected == Kind::Finite)
        {
            continue;
        }
        if(kind == expected)
        {
            writeAt(a + e * bytes, type, Kind::Finite);
            writeAt(b + e * bytes, type, Kind::Finite);
            ++match.zeroed;
        }
        else if(match.disagreements++ == 0)
        {
            match.first = "storage element " + std::to_string(e) + ": engine " + kindName(kind)
                          + ", reference " + kindName(expected);
        }
    }
    if(match.zeroed != 0)
    {
        engine.markHostModified();
        reference.markHostModified();
    }
    return match;
}

} // namespace hipdnn_integration_tests::model_runner::detail
