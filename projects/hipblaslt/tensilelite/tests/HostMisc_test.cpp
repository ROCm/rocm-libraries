// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Enum <-> string conversions, stream operators, error paths and small
// helpers of the TensileLite host library that the rest of the suite does not
// reach: PerformanceMetric, ActivationType, TensorOp, KernelLanguage,
// ScalarValue, CustomArgType, ConstantVariant helpers, KernelArguments
// printing/iteration, the MLP classification net, AMDGPU helpers, StreamK
// split helpers, TensorDescriptor dimension edits and Debug bit accessors.

#include <gtest/gtest.h>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/Activation.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/KernelArguments.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/MLPClassification.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/ScalarValueTypes.hpp>
#include <Tensile/StreamK.hpp>
#include <Tensile/TensorDescriptor.hpp>
#include <Tensile/TensorOps.hpp>
#include <Tensile/Utils.hpp>

#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace TensileLite;

namespace
{
    template <typename T>
    T readFrom(std::string const& text)
    {
        std::istringstream in(text);
        T                  value{};
        in >> value;
        return value;
    }

    template <typename T>
    std::string writeTo(T const& value)
    {
        std::ostringstream out;
        out << value;
        return out.str();
    }

    // Sets an environment variable for the lifetime of the object and puts the
    // previous value back afterwards.
    class ScopedEnv
    {
    public:
        ScopedEnv(const char* name, const char* value)
            : m_name(name)
        {
            if(const char* old = std::getenv(name))
                m_old = old;
            ::setenv(name, value, 1);
        }
        ~ScopedEnv()
        {
            if(m_old)
                ::setenv(m_name.c_str(), m_old->c_str(), 1);
            else
                ::unsetenv(m_name.c_str());
        }

    private:
        std::string                m_name;
        std::optional<std::string> m_old;
    };
}

// ---------------------------------------------------------------------------
// PerformanceMetric
// ---------------------------------------------------------------------------

TEST(PerformanceMetricNames, StreamExtractionAcceptsNamesAbbrevsAndLowerCase)
{
    EXPECT_EQ(readFrom<PerformanceMetric>("Auto"), PerformanceMetric::Auto);
    EXPECT_EQ(readFrom<PerformanceMetric>("CUEfficiency"), PerformanceMetric::CUEfficiency);
    EXPECT_EQ(readFrom<PerformanceMetric>("cuefficiency"), PerformanceMetric::CUEfficiency);
    EXPECT_EQ(readFrom<PerformanceMetric>("CUEff"), PerformanceMetric::CUEfficiency);
    EXPECT_EQ(readFrom<PerformanceMetric>("cueff"), PerformanceMetric::CUEfficiency);
    EXPECT_EQ(readFrom<PerformanceMetric>("DvEff"), PerformanceMetric::DeviceEfficiency);
    EXPECT_EQ(readFrom<PerformanceMetric>("MLP"), PerformanceMetric::ExperimentalMLP);
    EXPECT_EQ(readFrom<PerformanceMetric>("experimentalstreamk"),
              PerformanceMetric::ExperimentalStreamK);

    for(int i = 0; i < static_cast<int>(PerformanceMetric::Count); i++)
    {
        auto m = static_cast<PerformanceMetric>(i);
        EXPECT_EQ(readFrom<PerformanceMetric>(ToString(m)), m);
        EXPECT_EQ(readFrom<PerformanceMetric>(TypeAbbrev(m)), m);
    }

    EXPECT_THROW(readFrom<PerformanceMetric>("NotAMetric"), std::runtime_error);
}

// ---------------------------------------------------------------------------
// ActivationType
// ---------------------------------------------------------------------------

TEST(ActivationNames, RoundTripsEveryNamedActivation)
{
    const std::vector<std::pair<ActivationType, std::string>> table
        = {{ActivationType::Abs, "Abs"},
           {ActivationType::Clippedrelu, "Clippedrelu"},
           {ActivationType::Exp, "Exp"},
           {ActivationType::Gelu, "Gelu"},
           {ActivationType::Geluscaling, "Geluscaling"},
           {ActivationType::Leakyrelu, "Leakyrelu"},
           {ActivationType::Relu, "Relu"},
           {ActivationType::Sigmoid, "Sigmoid"},
           {ActivationType::Tanh, "Tanh"},
           {ActivationType::DGelu, "Dgelu"},
           {ActivationType::DRelu, "Drelu"},
           {ActivationType::Silu, "Silu"},
           {ActivationType::Swish, "Swish"},
           {ActivationType::Clamp, "Clamp"},
           {ActivationType::All, "All"},
           {ActivationType::Hipblaslt_all, "Hipblaslt_all"},
           {ActivationType::None, "None"}};

    for(auto const& [type, name] : table)
    {
        SCOPED_TRACE(name);
        EXPECT_EQ(ToString(type), name);
        EXPECT_EQ(writeTo(type), name);
        EXPECT_EQ(readFrom<ActivationType>(name), type);
    }

    EXPECT_EQ(ToString(static_cast<ActivationType>(-12345)), "Invalid");
    EXPECT_THROW(readFrom<ActivationType>("relu"), std::runtime_error);
    EXPECT_THROW(readFrom<ActivationType>("NotAnActivation"), std::runtime_error);
}

// ---------------------------------------------------------------------------
// TensorOp
// ---------------------------------------------------------------------------

TEST(TensorOpNames, NamesSuffixesAndStreams)
{
    EXPECT_EQ(ToString(TensorOp::Type::None), "None");
    EXPECT_EQ(ToString(TensorOp::Type::ComplexConjugate), "ComplexConjugate");
    EXPECT_EQ(ToString(TensorOp::Type::Count), "Invalid");
    EXPECT_EQ(Suffix(TensorOp::Type::None), "");
    EXPECT_EQ(Suffix(TensorOp::Type::ComplexConjugate), "C");
    EXPECT_EQ(Suffix(TensorOp::Type::Count), "Invalid");

    TensorOp none;
    TensorOp conj = TensorOp::ComplexConjugate();
    EXPECT_EQ(conj.type, TensorOp::Type::ComplexConjugate);
    EXPECT_EQ(conj.name(), "ComplexConjugate");
    EXPECT_EQ(conj.suffix(), "C");
    EXPECT_EQ(TensorOp(TensorOp::Type::None).name(), "None");

    EXPECT_EQ(writeTo(conj), "ComplexConjugate");
    EXPECT_EQ(writeTo(TensorOp::Type::None), "None");

    EXPECT_EQ(TensorOp::GetType("ComplexConjugate"), TensorOp::Type::ComplexConjugate);
    EXPECT_EQ(TensorOp::GetType("C"), TensorOp::Type::ComplexConjugate);
    EXPECT_EQ(TensorOp::GetType("None"), TensorOp::Type::None);
    EXPECT_THROW(TensorOp::GetType("Conjugate"), std::runtime_error);

    EXPECT_EQ(readFrom<TensorOp::Type>("C"), TensorOp::Type::ComplexConjugate);
    TensorOp parsed;
    std::istringstream in("ComplexConjugate");
    in >> parsed;
    EXPECT_EQ(parsed.type, TensorOp::Type::ComplexConjugate);
    EXPECT_THROW(readFrom<TensorOp::Type>("bogus"), std::runtime_error);
}

// ---------------------------------------------------------------------------
// KernelLanguage / ScalarValue
// ---------------------------------------------------------------------------

TEST(KernelLanguageNames, NamesLookupsAndStreams)
{
    EXPECT_EQ(ToString(KernelLanguage::Any), "Any");
    EXPECT_EQ(ToString(KernelLanguage::Assembly), "Assembly");
    EXPECT_EQ(ToString(KernelLanguage::Source), "Source");
    EXPECT_EQ(ToString(KernelLanguage::Count), "Invalid");
    EXPECT_EQ(TypeAbbrev(KernelLanguage::Assembly), "Asm");
    EXPECT_EQ(TypeAbbrev(KernelLanguage::Source), "Src");
    EXPECT_EQ(TypeAbbrev(KernelLanguage::Count), "Invalid");

    EXPECT_EQ(KernelLanguageTypeInfo::Get("Assembly").m_kernelLanguage,
              KernelLanguage::Assembly);
    EXPECT_EQ(KernelLanguageTypeInfo::Get("Src").m_kernelLanguage, KernelLanguage::Source);
    EXPECT_EQ(KernelLanguageTypeInfo::Get(static_cast<int>(KernelLanguage::Any)).name, "Any");
    EXPECT_THROW(KernelLanguageTypeInfo::Get("Fortran"), std::runtime_error);
    EXPECT_THROW(KernelLanguageTypeInfo::Get(KernelLanguage::Count), std::runtime_error);

    EXPECT_EQ(readFrom<KernelLanguage>("Asm"), KernelLanguage::Assembly);
    EXPECT_EQ(readFrom<KernelLanguage>("Source"), KernelLanguage::Source);
    EXPECT_EQ(writeTo(KernelLanguage::Source), "Source");
    EXPECT_THROW(readFrom<KernelLanguage>("x"), std::runtime_error);
}

TEST(ScalarValueNames, NamesLookupsAndStreams)
{
    EXPECT_EQ(ToString(ScalarValue::Any), "Any");
    EXPECT_EQ(ToString(ScalarValue::One), "1");
    EXPECT_EQ(ToString(ScalarValue::NegativeOne), "-1");
    EXPECT_EQ(ToString(ScalarValue::Count), "Invalid");

    EXPECT_EQ(ScalarValueTypeInfo::Get("1").m_value, ScalarValue::One);
    EXPECT_EQ(ScalarValueTypeInfo::Get("-1").m_value, ScalarValue::NegativeOne);
    EXPECT_EQ(ScalarValueTypeInfo::Get(static_cast<int>(ScalarValue::Any)).m_value,
              ScalarValue::Any);
    EXPECT_THROW(ScalarValueTypeInfo::Get("2"), std::runtime_error);
    EXPECT_THROW(ScalarValueTypeInfo::Get(ScalarValue::Count), std::runtime_error);

    EXPECT_EQ(writeTo(ScalarValue::NegativeOne), "-1");
    EXPECT_EQ(writeTo(ScalarValue::One), "1");
    EXPECT_EQ(readFrom<ScalarValue>("-1"), ScalarValue::NegativeOne);
    EXPECT_EQ(readFrom<ScalarValue>("Any"), ScalarValue::Any);
    EXPECT_THROW(readFrom<ScalarValue>("0.5"), std::runtime_error);
}

// ---------------------------------------------------------------------------
// DataTypes
// ---------------------------------------------------------------------------

TEST(DataTypeHelpers, ElementSizesOfLessCommonTypes)
{
    EXPECT_EQ(GetElementSize(rocisa::DataType::Int64), 8.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::XFloat32), 4.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::Float8_fnuz), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::BFloat8_fnuz), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::Float8BFloat8), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::BFloat8Float8), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::Float8BFloat8_fnuz), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::BFloat8Float8_fnuz), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::E5M3), 1.0f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::Int4), 0.5f);
    EXPECT_EQ(GetElementSize(rocisa::DataType::Count), 1.0f);

    EXPECT_EQ(TypeAbbrev(rocisa::DataType::Count), "Invalid");
    EXPECT_EQ(TypeAbbrev(rocisa::DataType::Int4), "I4");
}

TEST(DataTypeHelpers, InfoLookupErrors)
{
    EXPECT_THROW(DataTypeInfo::Get(rocisa::DataType::Count), std::runtime_error);
    EXPECT_THROW(DataTypeInfo::Get(static_cast<int>(rocisa::DataType::Count) + 7),
                 std::runtime_error);
    EXPECT_THROW(DataTypeInfo::Get(std::string("NotAType")), std::runtime_error);
    EXPECT_EQ(DataTypeInfo::Get(std::string("Float")).dataType, rocisa::DataType::Float);
}

TEST(DataTypeHelpers, ConstantVariantToStringAndCompare)
{
    EXPECT_EQ(ToString(ConstantVariant(std::complex<float>(1.5f, -2.0f))),
              "(" + std::to_string(1.5f) + ", " + std::to_string(-2.0f) + ")");
    EXPECT_EQ(ToString(ConstantVariant(std::complex<double>(0.25, 4.0))),
              "(" + std::to_string(0.25) + ", " + std::to_string(4.0) + ")");
    EXPECT_EQ(ToString(ConstantVariant(int32_t(-7))), "-7");

    // Every scalar alternative compares by value.
    EXPECT_TRUE(CompareValue(ConstantVariant(2.0f), 2.0));
    EXPECT_FALSE(CompareValue(ConstantVariant(2.0f), 3.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(2.5), 2.5));
    EXPECT_FALSE(CompareValue(ConstantVariant(2.5), 2.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(std::complex<float>(3.0f, 0.0f)), 3.0));
    EXPECT_FALSE(CompareValue(ConstantVariant(std::complex<float>(3.0f, 1.0f)), 3.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(std::complex<double>(-1.0, 0.0)), -1.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(Half(0.5f)), 0.5));
    EXPECT_FALSE(CompareValue(ConstantVariant(Half(0.5f)), 1.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(int32_t(9)), 9.0));
    EXPECT_FALSE(CompareValue(ConstantVariant(int32_t(9)), 8.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(Float8_fnuz(1.0f)), 1.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(BFloat8_fnuz(2.0f)), 2.0));

    // Alternatives whose variant index differs from their rocisa::DataType value (these used
    // to dereference a null pointer or throw).
    EXPECT_TRUE(CompareValue(ConstantVariant(int64_t(-7)), -7.0));
    EXPECT_FALSE(CompareValue(ConstantVariant(int64_t(-7)), 7.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(BFloat16(1.5f)), 1.5));
    EXPECT_FALSE(CompareValue(ConstantVariant(BFloat16(1.5f)), 0.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(Float8(0.5f)), 0.5));
    EXPECT_FALSE(CompareValue(ConstantVariant(Float8(0.5f)), 0.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(BFloat8(-2.0f)), -2.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(int8_t(-3)), -3.0));
    EXPECT_FALSE(CompareValue(ConstantVariant(int8_t(-3)), 0.0));
    EXPECT_TRUE(CompareValue(ConstantVariant(E8(4.0f)), 4.0));
    EXPECT_FALSE(CompareValue(ConstantVariant(E8(4.0f)), 0.0));

    // Packed alternatives hold several values: there is no single value to compare.
    EXPECT_THROW(CompareValue(ConstantVariant(Int8x4(1, 1, 1, 1)), 1.0), std::runtime_error);
#ifndef _WIN32
    EXPECT_THROW(CompareValue(ConstantVariant(Float4x2()), 0.0), std::runtime_error);
#endif
}

TEST(DataTypeHelpers, ConstVariantCastConvertsFromTheHeldType)
{
    // Alternatives whose variant index equals their rocisa::DataType value.
    EXPECT_EQ(constVariantCast<double>(ConstantVariant(2.5f)), 2.5);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(0.25)), 0.25f);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(Half(0.5f))), 0.5f);
    EXPECT_EQ(constVariantCast<double>(ConstantVariant(int32_t(-9))), -9.0);
    EXPECT_EQ(static_cast<float>(constVariantCast<Half>(ConstantVariant(1.5f))), 1.5f);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(Float8_fnuz(1.0f))), 1.0f);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(BFloat8_fnuz(2.0f))), 2.0f);

    // Alternatives whose index differs from their rocisa::DataType value (these used to
    // dereference a null pointer or throw).
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(BFloat16(1.5f))), 1.5f);
    EXPECT_EQ(constVariantCast<double>(ConstantVariant(BFloat16(-3.0f))), -3.0);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(int8_t(-3))), -3.0f);
    EXPECT_EQ(constVariantCast<int32_t>(ConstantVariant(int8_t(7))), 7);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(Float8(0.5f))), 0.5f);
    EXPECT_EQ(constVariantCast<float>(ConstantVariant(BFloat8(-2.0f))), -2.0f);
    EXPECT_EQ(static_cast<float>(constVariantCast<BFloat16>(ConstantVariant(4.0f))), 4.0f);

    // Types with no scalar conversion are refused, not misread.
    EXPECT_THROW(constVariantCast<float>(ConstantVariant(int64_t(1))), std::runtime_error);
    EXPECT_THROW(constVariantCast<float>(ConstantVariant(std::complex<float>(1.0f, 0.0f))),
                 std::runtime_error);
    EXPECT_THROW(constVariantCast<float>(ConstantVariant(Int8x4(1, 1, 1, 1))),
                 std::runtime_error);
    EXPECT_THROW(constVariantCast<float>(ConstantVariant(E8(4.0f))), std::runtime_error);

    // Complex targets take real and complex values.
    EXPECT_EQ(constVariantCast<std::complex<float>>(ConstantVariant(2.0)),
              std::complex<float>(2.0f, 0.0f));
    EXPECT_EQ(constVariantCast<std::complex<double>>(
                  ConstantVariant(std::complex<float>(1.0f, -2.0f))),
              std::complex<double>(1.0, -2.0));
    EXPECT_THROW(constVariantCast<std::complex<float>>(ConstantVariant(Half(1.0f))),
                 std::runtime_error);

    // Packed targets convert only from themselves.
    auto i8x4 = constVariantCast<Int8x4>(ConstantVariant(Int8x4(1, 2, 3, 4)));
    EXPECT_EQ(i8x4, Int8x4(1, 2, 3, 4));
    EXPECT_THROW(constVariantCast<Int8x4>(ConstantVariant(1.0f)), std::runtime_error);
#ifndef _WIN32
    auto f4 = constVariantCast<Float4x2>(ConstantVariant(Float4x2(1.0f, 2.0f)));
    EXPECT_EQ(f4.getElement(0), 1.0f);
    EXPECT_EQ(f4.getElement(1), 2.0f);
    auto f6 = constVariantCast<Float6x32>(ConstantVariant(Float6x32(1.5f)));
    EXPECT_EQ(f6.getElement(0), 1.5f);
    EXPECT_EQ(f6.getElement(31), 1.5f);
    auto bf6 = constVariantCast<BFloat6x32>(ConstantVariant(BFloat6x32(3.0f)));
    EXPECT_EQ(bf6.getElement(5), 3.0f);
    EXPECT_THROW(constVariantCast<Float4x2>(ConstantVariant(1.0f)), std::runtime_error);
    EXPECT_THROW(constVariantCast<Float6x32>(ConstantVariant(BFloat6x32(1.0f))),
                 std::runtime_error);
#endif
}

TEST(DataTypeHelpers, CustomArgTypeStreams)
{
    for(int i = 0; i < static_cast<int>(CustomArgType::CustomArgType_Count); i++)
    {
        auto        t    = static_cast<CustomArgType>(i);
        std::string name = toString(t);
        SCOPED_TRACE(name);
        EXPECT_EQ(writeTo(t), name);
        EXPECT_EQ(readFrom<CustomArgType>(name), t);
    }
    // Name round-trips are covered by DataTypes_test.cpp; this covers the stream operators.
    EXPECT_THROW(toString(CustomArgType::CustomArgType_Count), std::runtime_error);
    EXPECT_THROW(readFrom<CustomArgType>("int3"), std::runtime_error);
}

// ---------------------------------------------------------------------------
// KernelArguments
// ---------------------------------------------------------------------------

TEST(KernelArgumentsBuffer, ScalarWidthsMatchSerializer)
{
    using DT = rocisa::DataType;
    struct Case
    {
        std::string_view name;
        DT               type;
        ConstantVariant  value;
        size_t           size;
    };
    const Case cases[] = {{"alpha", DT::Int32, 0.0f, sizeof(int32_t)},
                          {"beta", DT::Int8, int8_t{1}, sizeof(int32_t)},
                          {"alpha", DT::Half, static_cast<Half>(1.0f), sizeof(float)},
                          {"param", DT::Float, 1.0, sizeof(float)},
                          {"param", DT::Double, int32_t{1}, sizeof(double)},
                          {"param", DT::Int32, int32_t{1}, sizeof(int32_t)},
                          {"param", DT::Int8, int32_t{1}, sizeof(int8_t)},
                          {"param", DT::Half, 1.0, sizeof(Half)},
                          {"param", DT::BFloat16, 1.0, sizeof(BFloat16)},
                          {"param", DT::ComplexFloat, 1.0, sizeof(std::complex<float>)},
                          {"param", DT::ComplexDouble, 1.0f, sizeof(std::complex<double>)}};
    for(auto const& tc : cases)
    {
        SCOPED_TRACE(::testing::Message() << tc.name << " type=" << int(tc.type));
        KernelArgumentsCounter counter;
        KernelArguments        actual(false);
        counter.append(tc.name, tc.value, tc.type);
        actual.append(tc.name, tc.value, tc.type);
        EXPECT_EQ(actual.size(), tc.size);
        EXPECT_EQ(counter.size(), actual.size());

        KernelArgumentsCounter zeroCounter;
        KernelArguments        zeroActual(false);
        zeroCounter.append(tc.name, 0.0f, tc.type);
        zeroActual.append(tc.name, 0.0f, tc.type);
        EXPECT_EQ(zeroActual.size(), tc.size);
        EXPECT_EQ(zeroCounter.size(), zeroActual.size());
    }
}

TEST(KernelArgumentsBuffer, ExternalBufferAcceptsExactSize)
{
    KernelArgumentsCounter counter;
    counter.append<uint32_t>("first", 11);
    counter.append<uint32_t>("last", 22);
    std::vector<uint8_t> storage(counter.size());

    KernelArguments actual(false);
    actual.useExternalPointer(storage.data(), storage.size());
    actual.append<uint32_t>("first", 11);
    ASSERT_NO_THROW(actual.append<uint32_t>("last", 22));
    EXPECT_EQ(actual.size(), counter.size());
    EXPECT_THROW(actual.append<uint8_t>("overflow", 1), std::runtime_error);
    EXPECT_EQ(actual.size(), storage.size());
    uint32_t last = 0;
    std::memcpy(&last, storage.data() + sizeof(uint32_t), sizeof(last));
    EXPECT_EQ(last, 22u);
}

TEST(KernelArgumentsBuffer, UnboundArgumentsBlockDataUntilBound)
{
    KernelArguments args(true);
    args.reserve(64, 4);
    args.append<int32_t>("first", 0x01020304);
    args.appendUnbound<int32_t>("second");

    EXPECT_FALSE(args.isFullyBound());
    EXPECT_THROW(args.data(), std::runtime_error);
    EXPECT_THROW(args.rawdata(), std::runtime_error);
    EXPECT_THROW(args.begin(), std::runtime_error);

    args.bind("second", int32_t(0x55));
    EXPECT_TRUE(args.isFullyBound());
    EXPECT_NE(args.data(), nullptr);
    EXPECT_EQ(args.rawdata(), static_cast<uint8_t const*>(args.data()));
    EXPECT_EQ(args.size(), 8u);
    int32_t second = 0;
    std::memcpy(&second, args.rawdata() + 4, sizeof(second));
    EXPECT_EQ(second, 0x55);
}

TEST(KernelArgumentsBuffer, IteratorWalksEveryArgument)
{
    KernelArguments args(true);
    args.append<int32_t>("a", 11);
    args.append<int32_t>("b", 22);
    args.append<int64_t>("c", 33);

    std::vector<size_t> sizes;
    for(auto it = args.begin(); it != args.end(); ++it)
        sizes.push_back(it->second);
    EXPECT_EQ(sizes, (std::vector<size_t>{4, 4, 8}));

    auto it = args.begin();
    EXPECT_EQ(*static_cast<int32_t const*>((*it).first), 11);
    auto prev = it++;
    EXPECT_EQ(*static_cast<int32_t const*>(prev->first), 11);
    EXPECT_EQ(*static_cast<int32_t const*>(it->first), 22);
    ++it;
    EXPECT_EQ(*static_cast<int64_t const*>(it->first), 33);
    ++it;
    EXPECT_TRUE(it == args.end());
    // Post-increment and pre-increment at the end are no-ops.
    auto atEnd = it++;
    EXPECT_TRUE(atEnd == args.end());
    ++it;
    EXPECT_TRUE(it == args.end());
    it.reset();
    EXPECT_TRUE(it == args.begin());

    KernelArguments::const_iterator named(args, "b");
    EXPECT_EQ(*static_cast<int32_t const*>(named->first), 22);
    KernelArguments::const_iterator missing(args, "zzz");
    EXPECT_TRUE(missing == args.end());
}

TEST(KernelArgumentsBuffer, IteratorRequiresLoggingAndExternalPointerIsUsed)
{
    KernelArguments quiet(false);
    quiet.append<int32_t>("a", 1);
    EXPECT_TRUE(quiet.isFullyBound());
    EXPECT_THROW(quiet.begin(), std::runtime_error);
    EXPECT_THROW(KernelArguments::const_iterator(quiet, "a"), std::runtime_error);
    EXPECT_THROW(quiet.bind("a", int32_t(2)), std::runtime_error);

    alignas(8) uint8_t storage[32] = {};
    KernelArguments    external(false);
    external.useExternalPointer(storage, sizeof(storage));
    external.append<int32_t>("x", 0x11223344);
    EXPECT_EQ(external.data(), static_cast<void const*>(storage));
    int32_t readBack = 0;
    std::memcpy(&readBack, storage, sizeof(readBack));
    EXPECT_EQ(readBack, 0x11223344);
}

// ---------------------------------------------------------------------------
// MLP classification net
// ---------------------------------------------------------------------------

namespace
{
    using namespace TensileLite::MLPClassification;

    // A dense layer of the given shape whose weights are all `w` and whose
    // bias is all `b`.
    DenseLayer uniformLayer(size_t in, size_t out, float w, float b)
    {
        return DenseLayer(std::vector<float>(in * out, w), std::vector<float>(out, b));
    }

    MLPNet linearNet(size_t hidden)
    {
        MLPNet net;
        net.scaler.mean  = std::vector<float>(12, 0.0f);
        net.scaler.scale = std::vector<float>(12, 1.0f);
        ResBlock block;
        block.linear1 = uniformLayer(12, hidden, 0.0f, 1.0f);
        block.linear2 = uniformLayer(hidden, 12, 0.0f, 0.5f);
        block.res     = uniformLayer(12, 12, 0.0f, 0.25f);
        net.res_blocks.push_back(block);
        net.dense = uniformLayer(12, 3, 0.0f, 2.0f);
        return net;
    }
}

TEST(MLPNetPrediction, DenseLayerShapesAndWeights)
{
    // Every specialised input width plus the generic fallback.
    for(size_t in : {3u, 10u, 16u, 32u, 64u, 128u, 256u})
    {
        SCOPED_TRACE(in);
        std::vector<float> w(in * 2);
        for(size_t i = 0; i < w.size(); i++)
            w[i] = static_cast<float>(i);
        DenseLayer layer(w, {1.0f, 2.0f});
        EXPECT_EQ(layer.size_in, in);
        EXPECT_EQ(layer.size_out, 2u);
        EXPECT_EQ(layer.weights(), w);
    }
    EXPECT_THROW(DenseLayer(std::vector<float>(7, 1.0f), {1.0f, 2.0f}), std::runtime_error);

    DenseLayer empty;
    EXPECT_TRUE(empty.weights().empty());
}

TEST(MLPNetPrediction, PredictWithResidualBlockMatchesHandComputation)
{
    // All weights zero: the res block yields relu(relu(b2) + b_res) = 0.75 for
    // each of its 12 outputs, and the dense layer returns its bias.
    for(size_t hidden : {10u, 16u, 32u, 64u, 128u, 256u})
    {
        SCOPED_TRACE(hidden);
        MLPNet net = linearNet(hidden);
        EXPECT_TRUE(net.valid(true));
        auto out = net.predict({128.0f, 256.0f, 1.0f, 64.0f});
        ASSERT_EQ(out.size(), 3u);
        for(float v : out)
            EXPECT_FLOAT_EQ(v, 2.0f);
    }

    // Dense layer with unit weights over the res block's output: 12 * 0.75 + 2.
    MLPNet net = linearNet(16);
    net.dense  = uniformLayer(12, 1, 1.0f, 2.0f);
    auto out   = net.predict({20000.0f, 20000.0f, 64.0f, 20000.0f});
    ASSERT_EQ(out.size(), 1u);
    EXPECT_FLOAT_EQ(out[0], 11.0f);
}

TEST(MLPNetPrediction, ValidityChecksReportEveryInconsistency)
{
    {
        MLPNet net = linearNet(16);
        net.scaler.scale.pop_back();
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    {
        MLPNet net          = linearNet(16);
        net.scaler.scale[0] = 0.0f;
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    {
        MLPNet net = linearNet(16);
        net.dense.B.push_back(1.0f);
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    {
        // linear2 does not consume linear1's output.
        MLPNet net                = linearNet(16);
        net.res_blocks[0].linear2 = uniformLayer(10, 12, 0.0f, 0.0f);
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    {
        // The residual layer has the wrong shape.
        MLPNet net            = linearNet(16);
        net.res_blocks[0].res = uniformLayer(12, 10, 0.0f, 0.0f);
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    {
        // Dense input does not match the last block's output.
        MLPNet net = linearNet(16);
        net.dense  = uniformLayer(10, 1, 0.0f, 0.0f);
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    {
        // Scaler does not match the network input.
        MLPNet net       = linearNet(16);
        net.scaler.mean  = std::vector<float>(10, 0.0f);
        net.scaler.scale = std::vector<float>(10, 1.0f);
        EXPECT_FALSE(net.valid(true));
        EXPECT_FALSE(net.valid(false));
    }
    EXPECT_EQ(linearNet(16).description(), "MLPNet");
}

// ---------------------------------------------------------------------------
// AMDGPU
// ---------------------------------------------------------------------------

TEST(AMDGPUTargeting, RunsKernelTargetingAndDescription)
{
    AMDGPU gpu(AMDGPU::Processor::gfx942, 304, "TestDevice", 0x74a1);
    EXPECT_EQ(gpu.type(), AMDGPU::Type());
    EXPECT_TRUE(gpu.runsKernelTargeting(AMDGPU::Processor::gfx942));
    EXPECT_FALSE(gpu.runsKernelTargeting(AMDGPU::Processor::gfx950));
    EXPECT_FALSE(gpu.runsKernelTargeting(AMDGPU::Processor::gfx803));
    EXPECT_TRUE(gpu.runsKernelTargeting(AMDGPU::Processor::gfx900));
    EXPECT_FALSE(gpu.runsKernelTargeting(AMDGPU::Processor::gfx90a));

    std::string desc = gpu.description();
    EXPECT_NE(desc.find("TestDevice(304-CU gfx942"), std::string::npos) << desc;
    EXPECT_NE(desc.find("PCI ChipId: 0x74a1"), std::string::npos) << desc;

    AMDGPU noChip(AMDGPU::Processor::gfx950, 256, "Other", std::nullopt);
    EXPECT_EQ(noChip.description().find("PCI ChipId"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Utils
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TensorDescriptor
// ---------------------------------------------------------------------------

TEST(TensorDescriptorDims, AppendDimPaddingAndCollapse)
{
    TensorDescriptor t("t", rocisa::DataType::Float, {4, 3}, {1, 4});
    t.appendDim(2);
    ASSERT_EQ(t.dimensions(), 3u);
    EXPECT_EQ(t.sizes()[2], 2u);
    EXPECT_EQ(t.strides()[2], 12u);
    EXPECT_EQ(t.totalLogicalElements(), 24u);

    t.appendDim(5, 100);
    ASSERT_EQ(t.dimensions(), 4u);
    EXPECT_EQ(t.strides()[3], 100u);

    EXPECT_EQ(t.dimensionPadding(0), 0);
    EXPECT_EQ(t.dimensionPadding(1), 0);
    EXPECT_EQ(t.dimensionPadding(2), 0);
    EXPECT_EQ(t.dimensionPadding(3), 100 - 24);
    EXPECT_THROW(t.dimensionPadding(4), std::runtime_error);

    // [1, 3) are unpadded, so they collapse into one dimension.
    t.collapseDims(0, 3);
    ASSERT_EQ(t.dimensions(), 2u);
    EXPECT_EQ(t.sizes()[0], 24u);
    EXPECT_EQ(t.sizes()[1], 5u);
    EXPECT_EQ(t.totalLogicalElements(), 120u);

    // A single-dimension range is a no-op.
    t.collapseDims(1, 2);
    EXPECT_EQ(t.dimensions(), 2u);

    // The padded dimension cannot be folded into its predecessor.
    EXPECT_THROW(t.collapseDims(0, 2), std::runtime_error);
    EXPECT_THROW(t.collapseDims(1, 0), std::runtime_error);
    EXPECT_THROW(t.collapseDims(2, 3), std::runtime_error);

    TensorDescriptor padded("p", rocisa::DataType::Float, {4, 3}, {2, 10});
    EXPECT_EQ(padded.dimensionPadding(0), 1);
    EXPECT_EQ(padded.dimensionPadding(1), 10 - 8);
}

// ---------------------------------------------------------------------------
// StreamK helpers
// ---------------------------------------------------------------------------

TEST(StreamKWorkSplit, ComputeSplitAndRowUniformity)
{
    // No grid: nothing is split.
    auto none = StreamK::Static::computeSplit(8, 4, 0, 1, false);
    EXPECT_EQ(none.extraIters, 0u);

    // Force-DP-only leaves every tile whole, which is trivially row uniform.
    auto dp = StreamK::Static::computeSplit(8, 4, 3, 1, true);
    EXPECT_TRUE(StreamK::Static::isRowUniform(dp, 8, 4, 3));

    // 2 tiles of 5 iterations on 4 workgroups: chunks of 2 with 2 leftover.
    // Under the global mapping that is not uniform, but per-tile extras are.
    auto split = StreamK::Static::computeSplit(2, 5, 4, 1, false);
    EXPECT_EQ(split.extraIters, 2u);
    EXPECT_FALSE(StreamK::Static::isRowUniform(split, 2, 5, 4, false, false));
    EXPECT_FALSE(StreamK::Static::isRowUniform(split, 2, 5, 4, true, false));
    EXPECT_TRUE(StreamK::Static::isRowUniform(split, 2, 5, 4, true, true));
}

TEST(StreamKWorkSplit, WorkgroupIterRangeGlobalMapping)
{
    // 2 tiles x 5 iterations over 3 workgroups: W = 3, E = 1.
    auto r0 = StreamK::Static::workgroupIterRange(0, 2, 5, 3, false, false);
    auto r1 = StreamK::Static::workgroupIterRange(1, 2, 5, 3, false, false);
    auto r2 = StreamK::Static::workgroupIterRange(2, 2, 5, 3, false, false);
    EXPECT_EQ(r0.start, 0u);
    EXPECT_EQ(r0.end, 4u);
    EXPECT_EQ(r1.start, 4u);
    EXPECT_EQ(r1.end, 7u);
    EXPECT_EQ(r2.start, 7u);
    EXPECT_EQ(r2.end, 10u);

    // Degenerate inputs give an empty range.
    auto empty = StreamK::Static::workgroupIterRange(0, 0, 5, 3, false, false);
    EXPECT_EQ(empty.start, 0u);
    EXPECT_EQ(empty.end, 0u);
}

TEST(StreamKWorkSplit, ParallelReductionRowUniform)
{
    using origami::reduction_t;
    EXPECT_TRUE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 8, 0, true, 4));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::tree, 8, 0, true, 4));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 8, 1, true, 4));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 8, 0, false, 4));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 0, 0, true, 4));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 8, 0, true, 0));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 9, 0, true, 4));
    EXPECT_FALSE(StreamK::isParallelReductionRowUniform(reduction_t::parallel, 4, 0, true, 4));
}

// ---------------------------------------------------------------------------
// Debug
// ---------------------------------------------------------------------------

TEST(DebugSettings, BitAccessorsFollowTensileDb)
{
    {
        ScopedEnv db("TENSILE_DB", "0x2800");
        Debug::Instance().reloadDebugBitsForTest();
        EXPECT_TRUE(Debug::Instance().printTensorModeHex());
        EXPECT_TRUE(Debug::Instance().printLibraryVersion());
        EXPECT_FALSE(Debug::Instance().printDataInit());
    }
    Debug::Instance().reloadDebugBitsForTest();
    EXPECT_FALSE(Debug::Instance().printTensorModeHex());
    EXPECT_FALSE(Debug::Instance().printLibraryVersion());

    // Values that are only read from the environment at construction keep
    // their defaults in the test binary.
    EXPECT_FALSE(Debug::Instance().getBenchmark());
    EXPECT_FALSE(Debug::Instance().gridBasedBatchExp());
}

// The constructor parses every environment knob once. Run it in a child
// process where the singleton has not been built yet.
TEST(DebugSettings, ConstructorParsesEnvironmentKnobs)
{
    const std::string oldStyle               = ::testing::FLAGS_gtest_death_test_style;
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
        {
            ::setenv("TENSILE_DB", "0x2000", 1);
            ::setenv("TENSILE_DB2", "0x1", 1);
            ::setenv("TENSILE_NAIVE_SEARCH", "1", 1);
            ::setenv("TENSILE_STREAMK_DATA_PARALLEL", "1", 1);
            ::setenv("TENSILE_SOLUTION_SELECTION_METHOD", "2", 1);
            ::setenv("TENSILE_PREDICTION_LIB", "1", 1);
            ::setenv("TENSILE_SOLUTION_INDEX", "42", 1);
            ::setenv("TENSILE_METRIC", "CUEfficiency", 1);
            ::setenv("GRIDBASED_TOPSOLS", "5", 1);
            ::setenv("TENSILE_BENCHMARK", "1", 1);
            ::setenv("TENSILE_GRIDBASED_KDTREE", "1", 1);
            ::setenv("TENSILE_GRIDBASED_BATCH_EXP", "1", 1);
            ::setenv("TENSILE_ENABLE_MARKER", "0", 1);
            ::setenv("TENSILE_DISABLE_STAGGERU", "1", 1);
            ::setenv("HIPBLASLT_USO_BYPASS_REFUSALS", "On", 1);
            auto& d  = Debug::Instance();
            bool  ok = d.printLibraryVersion() && d.getBenchmark() && d.gridBasedBatchExp()
                      && d.getSolutionIndex() == 42 && d.getMetric() == "CUEfficiency"
                      && d.naivePropertySearch() && d.useStreamKDataParrallel()
                      && d.useExperimentalSelection() == 2 && d.usePredictionLibrary()
                      && d.getGridbasedTopSols() == 5 && d.gridBasedKDTree()
                      && d.disableStaggerU() && d.bypassUniformSummationOrderRefusals();
            std::exit(ok ? 0 : 1);
        },
        ::testing::ExitedWithCode(0),
        "");
    ::testing::FLAGS_gtest_death_test_style = oldStyle;
}
