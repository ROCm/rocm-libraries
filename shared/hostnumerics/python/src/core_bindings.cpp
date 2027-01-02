// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <string>

#include <roc/hostnumerics/scalar_storage.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace roc::hostnumerics;

namespace roc::hostnumerics::python_bindings {
void registerCoreBindings(nb::module_& module) {
    nb::enum_<ScalarCategory>(module, "ScalarCategory")
        .value("Boolean", ScalarCategory::Boolean)
        .value("SignedInteger", ScalarCategory::SignedInteger)
        .value("UnsignedInteger", ScalarCategory::UnsignedInteger)
        .value("FloatingPoint", ScalarCategory::FloatingPoint)
        .value("Complex", ScalarCategory::Complex);

    nb::enum_<ScalarType>(module, "ScalarType")
        .value("Boolean", ScalarType::Boolean)
        .value("Int4", ScalarType::Int4)
        .value("Int8", ScalarType::Int8)
        .value("Int16", ScalarType::Int16)
        .value("Int32", ScalarType::Int32)
        .value("Int64", ScalarType::Int64)
        .value("UInt4", ScalarType::UInt4)
        .value("UInt8", ScalarType::UInt8)
        .value("UInt16", ScalarType::UInt16)
        .value("UInt32", ScalarType::UInt32)
        .value("UInt64", ScalarType::UInt64)
        .value("Float4E2M1", ScalarType::Float4E2M1)
        .value("Float6E2M3", ScalarType::Float6E2M3)
        .value("Float6E3M2", ScalarType::Float6E3M2)
        .value("Float8E4M3", ScalarType::Float8E4M3)
        .value("Float8E5M2", ScalarType::Float8E5M2)
        .value("Float8E4M3Fnuz", ScalarType::Float8E4M3Fnuz)
        .value("Float8E5M2Fnuz", ScalarType::Float8E5M2Fnuz)
        .value("E4M3", ScalarType::E4M3)
        .value("E5M3", ScalarType::E5M3)
        .value("E8M0", ScalarType::E8M0)
        .value("E8M0Zero", ScalarType::E8M0Zero)
        .value("Float16", ScalarType::Float16)
        .value("BFloat16", ScalarType::BFloat16)
        .value("Float32", ScalarType::Float32)
        .value("Float64", ScalarType::Float64)
        .value("ComplexFloat16", ScalarType::ComplexFloat16)
        .value("ComplexBFloat16", ScalarType::ComplexBFloat16)
        .value("ComplexFloat32", ScalarType::ComplexFloat32)
        .value("ComplexFloat64", ScalarType::ComplexFloat64);

    nb::class_<ScalarTypeInfo>(module, "ScalarTypeInfo")
        .def_prop_ro("name", [](const ScalarTypeInfo& info) { return std::string(info.name); })
        .def_ro("category", &ScalarTypeInfo::category)
        .def_ro("storage_bits", &ScalarTypeInfo::storageBits)
        .def_ro("exponent_bits", &ScalarTypeInfo::exponentBits)
        .def_ro("mantissa_bits", &ScalarTypeInfo::mantissaBits)
        .def_ro("exponent_bias", &ScalarTypeInfo::exponentBias)
        .def_ro("is_signed", &ScalarTypeInfo::isSigned)
        .def_ro("supports_nan", &ScalarTypeInfo::supportsNaN)
        .def_ro("supports_infinity", &ScalarTypeInfo::supportsInfinity)
        .def("is_packed", &ScalarTypeInfo::isPacked);

    module.def("scalar_type_info", &scalarTypeInfo, "type"_a);
    module.def("scalar_component_type", &scalarComponentType, "type"_a);

    nb::enum_<IntegerRounding>(module, "IntegerRounding")
        .value("TowardZero", IntegerRounding::TowardZero)
        .value("NearestEven", IntegerRounding::NearestEven);
    nb::enum_<IntegerOverflow>(module, "IntegerOverflow")
        .value("Identity", IntegerOverflow::Identity)
        .value("Saturate", IntegerOverflow::Saturate)
        .value("ModuloWrap", IntegerOverflow::ModuloWrap);
    nb::enum_<FloatingRounding>(module, "FloatingRounding")
        .value("NearestEven", FloatingRounding::NearestEven)
        .value("TowardZero", FloatingRounding::TowardZero);
    nb::enum_<FloatingSourcePrecision>(module, "FloatingSourcePrecision")
        .value("Float32", FloatingSourcePrecision::Float32)
        .value("Direct", FloatingSourcePrecision::Direct);
    nb::enum_<FloatingOverflow>(module, "FloatingOverflow")
        .value("FormatDefault", FloatingOverflow::FormatDefault)
        .value("SaturateFinite", FloatingOverflow::SaturateFinite)
        .value("InfinityToNaN", FloatingOverflow::InfinityToNaN);
    nb::enum_<E8M0Underflow>(module, "E8M0Underflow")
        .value("Nearest", E8M0Underflow::Nearest)
        .value("FlushBelowFloat32Normal", E8M0Underflow::FlushBelowFloat32Normal);
    nb::class_<ScalarConversionOptions>(module, "ScalarConversionOptions")
        .def(nb::init<IntegerRounding, IntegerOverflow, FloatingRounding, FloatingSourcePrecision,
                      FloatingOverflow, E8M0Underflow>(),
             "integer_rounding"_a, "integer_overflow"_a,
             "bfloat16_rounding"_a = FloatingRounding::NearestEven,
             "floating_source_precision"_a = FloatingSourcePrecision::Float32,
             "floating_overflow"_a = FloatingOverflow::FormatDefault,
             "e8m0_underflow"_a = E8M0Underflow::Nearest)
        .def_rw("floating_source_precision", &ScalarConversionOptions::floatingSourcePrecision)
        .def_rw("floating_overflow", &ScalarConversionOptions::floatingOverflow)
        .def_rw("bfloat16_rounding", &ScalarConversionOptions::bfloat16Rounding)
        .def_rw("e8m0_underflow", &ScalarConversionOptions::e8m0Underflow)
        .def_rw("integer_rounding", &ScalarConversionOptions::integerRounding)
        .def_rw("integer_overflow", &ScalarConversionOptions::integerOverflow);
}
}  // namespace roc::hostnumerics::python_bindings
