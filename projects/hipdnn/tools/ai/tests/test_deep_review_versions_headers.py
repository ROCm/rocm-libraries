# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Regression tests for the C++ header parser of the hipdnn-deep-review versions.py helper.

Each test feeds `parse_header` (and `preprocess`) text copied verbatim from a real
projects/hipdnn header at rocm-libraries commit d1d1e51245a6, then compares a before/after pair
with `Check.compare`, the comparison the checker runs on the declarations of a changed header.
The wrappers around an excerpt (an enclosing namespace or class, or a derived edit) are
written in the tests and named as such.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-deep-review"
    / "scripts"
    / "versions.py"
)


@pytest.fixture(scope="module")
def versions():
    spec = importlib.util.spec_from_file_location(
        "hipdnn_deep_review_versions_headers", SCRIPT
    )
    assert spec and spec.loader, f"could not load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------
# Verbatim excerpts, projects/hipdnn at rocm-libraries d1d1e51245a6
# ---------------------------------------------------------------------------------------------

JSON = "projects/hipdnn/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/utilities/json"
SDK = "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk"

# json/Graph.hpp lines 199-269: an explicit specialization of the function template `to`.
TO_NODE = r"""template <>
inline auto to<data_objects::Node>(flatbuffers::FlatBufferBuilder& builder,
                                   const nlohmann::json& entry)
{
    auto type = entry.at("type").get<data_objects::NodeAttributes>();
    const auto name = entry.at("name").get<std::string>();
    const auto computeDataType = entry.at("compute_data_type").get<data_objects::DataType>();

    const flatbuffers::Offset<void> node = [&]() {
        switch(type)
        {
        case data_objects::NodeAttributes::BatchnormInferenceAttributes:
            return to<data_objects::BatchnormInferenceAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::BatchnormInferenceAttributesVarianceExt:
            return to<data_objects::BatchnormInferenceAttributesVarianceExt>(builder, entry)
                .Union();
        case data_objects::NodeAttributes::BatchnormBackwardAttributes:
            return to<data_objects::BatchnormBackwardAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::BatchnormAttributes:
            return to<data_objects::BatchnormAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::PointwiseAttributes:
            return to<data_objects::PointwiseAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::ConvolutionFwdAttributes:
            return to<data_objects::ConvolutionFwdAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::ConvolutionBwdAttributes:
            return to<data_objects::ConvolutionBwdAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::ConvolutionWrwAttributes:
            return to<data_objects::ConvolutionWrwAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::MatmulAttributes:
            return to<data_objects::MatmulAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::SdpaAttributes:
            return to<data_objects::SdpaAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::SdpaBackwardAttributes:
            return to<data_objects::SdpaBackwardAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::LayernormAttributes:
            return to<data_objects::LayernormAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::LayernormBackwardAttributes:
            return to<data_objects::LayernormBackwardAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::RMSNormAttributes:
            return to<data_objects::RMSNormAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::RMSNormBackwardAttributes:
            return to<data_objects::RMSNormBackwardAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::BlockScaleDequantizeAttributes:
            return to<data_objects::BlockScaleDequantizeAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::BlockScaleQuantizeAttributes:
            return to<data_objects::BlockScaleQuantizeAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::CustomOpAttributes:
            return to<data_objects::CustomOpAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::ReductionAttributes:
            return to<data_objects::ReductionAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::ResampleFwdAttributes:
            return to<data_objects::ResampleFwdAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::ResampleBwdAttributes:
            return to<data_objects::ResampleBwdAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::MoeGroupedMatmulAttributes:
            return to<data_objects::MoeGroupedMatmulAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::MoeGroupedMatmulBwdAttributes:
            return to<data_objects::MoeGroupedMatmulBwdAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::GdnAttributes:
            return to<data_objects::GdnAttributes>(builder, entry).Union();
        case data_objects::NodeAttributes::KdaAttributes:
            return to<data_objects::KdaAttributes>(builder, entry).Union();
        default:
            throw std::runtime_error("hipdnn_flatbuffers_sdk::json::to<data_objects::Node>(): "
                                     "Unsupported NodeAttributes type: "
                                     + std::string{EnumNameNodeAttributes(type)});
        }
    }();

    return data_objects::CreateNode(
        builder, builder.CreateString(name), computeDataType, type, node);
}"""

# json/ConvolutionFwdAttributes.hpp lines 33-56: another specialization of the same template.
TO_CONV = r"""template <>
inline auto to<data_objects::ConvolutionFwdAttributes>(flatbuffers::FlatBufferBuilder& builder,
                                                       const nlohmann::json& entry)
{
    auto& inputs = entry.at("inputs");
    auto& outputs = entry.at("outputs");
    auto& params = entry.at("parameters");

    const std::vector<int64_t> prePadding = params.at("pre_padding").get<std::vector<int64_t>>();
    const std::vector<int64_t> postPadding = params.at("post_padding").get<std::vector<int64_t>>();
    const std::vector<int64_t> stride = params.at("stride").get<std::vector<int64_t>>();
    const std::vector<int64_t> dilation = params.at("dilation").get<std::vector<int64_t>>();

    return data_objects::CreateConvolutionFwdAttributesDirect(
        builder,
        inputs.at("x_tensor_uid").get<int64_t>(),
        inputs.at("w_tensor_uid").get<int64_t>(),
        outputs.at("y_tensor_uid").get<int64_t>(),
        &prePadding,
        &postPadding,
        &stride,
        &dilation,
        params.at("conv_mode").get<data_objects::ConvMode>());
}"""

# frontend/include/hipdnn_frontend/attributes/TensorAttributes.hpp lines 153-175: a member
# function and a member function template of one name and one parameter list.
GET_BY_VALUE = r"""    std::optional<pass_by_values_t>
        get_pass_by_value() const // NOLINT(readability-identifier-naming)
    {
        return _isRuntimePassByValue && hasValue() ? std::optional<pass_by_values_t>{_value}
                                                   : std::nullopt;
    }

    /**
     * @brief Typed convenience wrapper over get_pass_by_value().
     * @tparam T The expected scalar type
     * @return The value iff runtime-with-default and the stored scalar is a T;
     *         std::nullopt otherwise (absent, or present but a different type).
     */
    template <typename T>
    std::optional<T> get_pass_by_value() const // NOLINT(readability-identifier-naming)
    {
        const std::optional<pass_by_values_t> value = get_pass_by_value();
        if(value && std::holds_alternative<T>(*value))
        {
            return std::get<T>(*value);
        }
        return std::nullopt;
    }"""

# plugin_sdk/.../EnginePluginTypeTraits.hpp lines 33-42: a trait and its SFINAE specialization.
HAS_MANAGER = r"""template <typename T, typename = void>
struct HasGetEngineManager : std::false_type
{
};

template <typename T>
struct HasGetEngineManager<T, std::void_t<decltype(std::declval<T&>().getEngineManager())>>
    : std::true_type
{
};"""

# plugin_sdk/.../EnginePluginTypeTraits.hpp lines 47-59: a specialization whose arguments hold
# nested parentheses and span lines.
HAS_COPY = r"""template <typename T, typename = void>
struct HasCopyEngineIds : std::false_type
{
};

template <typename T>
struct HasCopyEngineIds<
    T,
    std::void_t<decltype(T::copyEngineIds(
        std::declval<int64_t*>(), std::declval<uint32_t>(), std::declval<uint32_t&>()))>>
    : std::true_type
{
};"""

# plugin_sdk/.../PluginApi.h lines 32-42: one macro defined by the branches of a conditional.
EXPORT = r"""#ifdef _WIN32
#ifdef HIPDNN_PLUGIN_STATIC_DEFINE
#define HIPDNN_PLUGIN_EXPORT
#else
#define HIPDNN_PLUGIN_EXPORT __declspec(dllexport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define HIPDNN_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#error "Unsupported platform or compiler"
#endif"""

# plugin_sdk/.../heuristics/uhd/adapters/TableAdapter.hpp lines 30-34 and 114-123: a member
# operator declared in its class and defined outside it.
VECTOR_HASH = r"""/// Hash function for std::vector<uint32_t> keys in the lookup table.
struct VectorHash
{
    std::size_t operator()(const std::vector<uint32_t>& vec) const;
};"""
VECTOR_HASH_DEF = r"""inline std::size_t VectorHash::operator()(const std::vector<uint32_t>& vec) const
{
    std::size_t seed = vec.size();
    for(const auto val : vec)
    {
        // Hash combining from Boost
        seed ^= static_cast<std::size_t>(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
    return seed;
}"""

# data_sdk/.../utilities/EngineNames.hpp lines 270-276: declaration macros with no semicolon.
REGISTER = r"""HIPDNN_REGISTER_ENGINE(HIP_MLOPS_ENGINE)
HIPDNN_REGISTER_ENGINE(HIPBLASLT_ENGINE)
HIPDNN_REGISTER_ENGINE(MIOPEN_ENGINE)
HIPDNN_REGISTER_ENGINE(MIOPEN_ENGINE_DETERMINISTIC)
HIPDNN_REGISTER_ENGINE(ASM_SDPA_ENGINE)
HIPDNN_REGISTER_ENGINE(HIP_FLASH2_ENGINE)
HIPDNN_REGISTER_ENGINE(ROCKE_ENGINE)"""

# json/Graph.hpp lines 74-77: a declaration macro whose argument holds braces.
ENUM_MACRO = r"""HIPDNN_JSON_SERIALIZE_ENUM(ConvMode,
                           {{ConvMode::UNSET, "UNSET"},
                            {ConvMode::CONVOLUTION, "CONVOLUTION"},
                            {ConvMode::CROSS_CORRELATION, "CROSS_CORRELATION"}})"""

JSON_PATH = f"{JSON}/Graph.hpp"
TRAITS_PATH = f"{SDK}/EnginePluginTypeTraits.hpp"
PLUGIN_API_PATH = f"{SDK}/PluginApi.h"
TABLE_PATH = f"{SDK}/heuristics/uhd/adapters/TableAdapter.hpp"
NAMES_PATH = (
    "projects/hipdnn/data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp"
)
TENSOR_PATH = (
    "projects/hipdnn/frontend/include/hipdnn_frontend/attributes/TensorAttributes.hpp"
)


# Wrappers: the namespaces and the class the excerpts sit in at their source.
def in_namespace(name, *parts):
    return f"namespace {name}\n{{\n" + "\n\n".join(parts) + "\n}\n"


def json_text(*parts):
    return in_namespace("hipdnn_flatbuffers_sdk::json", *parts)


def traits_text(*parts):
    return in_namespace("hipdnn_plugin_sdk", *parts)


def names_text(*lines):
    return in_namespace("hipdnn_data_sdk::utilities", "\n".join(lines))


def tensor_text(members):
    return in_namespace(
        "hipdnn_frontend::graph",
        "class TensorAttributes\n{\npublic:\n" + members + "\n};",
    )


def vector_hash_out_of_class():
    return in_namespace("hipdnn_plugin_sdk::uhd", VECTOR_HASH, VECTOR_HASH_DEF)


def vector_hash_in_class():
    """The out-of-class definition moved into the class: derived from the two excerpts."""
    method = VECTOR_HASH_DEF.replace(
        "inline std::size_t VectorHash::operator()", "std::size_t operator()"
    )
    body = "\n".join("    " + line if line else line for line in method.split("\n"))
    return in_namespace(
        "hipdnn_plugin_sdk::uhd", "struct VectorHash\n{\n" + body + "\n};"
    )


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def parse(versions, path, text, cset=False):
    return versions.parse_header(path, text, cset)[0]


def compare(versions, path, before, after, cset=False):
    """The additions, changes and removal candidates `Check.compare` reports for one header."""
    info = {"additions": [], "changes": [], "candidates": [], "d": {}, "patch": False}
    check = SimpleNamespace(_schema_order=versions.Check._schema_order)
    versions.Check.compare(
        check,
        "plugin_sdk",
        info,
        parse(versions, path, before, cset),
        parse(versions, path, after, cset),
    )
    return info


def kinds(decls, kind):
    return [d for d in decls if d.kind == kind]


def assert_only_removal(info, qname, display_part):
    assert info["additions"] == [] and info["changes"] == []
    assert [(c[0], c[1].qname) for c in info["candidates"]] == [("removal", qname)]
    assert display_part in info["candidates"][0][1].display


def assert_no_difference(info):
    assert (
        info["additions"] == [] and info["changes"] == [] and info["candidates"] == []
    )


# ---------------------------------------------------------------------------------------------
# (1) template arguments and template parameter lists are part of a function's identity
# ---------------------------------------------------------------------------------------------

TO = "hipdnn_flatbuffers_sdk::json::to"
NODE_PARAMS = ("flatbuffers::FlatBufferBuilder&", "const nlohmann::json&")


def test_specializations_of_one_function_template_have_distinct_identities(versions):
    funcs = kinds(parse(versions, JSON_PATH, json_text(TO_NODE, TO_CONV)), "func")
    assert [(d.qname, d.ident[1:], d.display) for d in funcs] == [
        (
            TO,
            (NODE_PARAMS, (), "", "<data_objects::Node>", "template<>"),
            "template <> inline auto to<data_objects::Node>"
            "(flatbuffers::FlatBufferBuilder& builder, const nlohmann::json& entry)",
        ),
        (
            TO,
            (
                NODE_PARAMS,
                (),
                "",
                "<data_objects::ConvolutionFwdAttributes>",
                "template<>",
            ),
            "template <> inline auto to<data_objects::ConvolutionFwdAttributes>"
            "(flatbuffers::FlatBufferBuilder& builder, const nlohmann::json& entry)",
        ),
    ]


def test_removed_function_template_specialization_is_a_removal(versions):
    info = compare(versions, JSON_PATH, json_text(TO_NODE, TO_CONV), json_text(TO_NODE))
    assert_only_removal(info, TO, "to<data_objects::ConvolutionFwdAttributes>")


def test_function_template_overload_has_its_own_identity(versions):
    funcs = kinds(parse(versions, TENSOR_PATH, tensor_text(GET_BY_VALUE)), "func")
    name = "hipdnn_frontend::graph::TensorAttributes::get_pass_by_value"
    assert [(d.qname, d.ident[1:], d.display) for d in funcs] == [
        (
            name,
            ((), ("const",), "", "", ""),
            "std::optional<pass_by_values_t> get_pass_by_value() const",
        ),
        (
            name,
            ((), ("const",), "", "", "template<typename>"),
            "template <typename T> std::optional<T> get_pass_by_value() const",
        ),
    ]


def test_removed_function_template_overload_is_a_removal(versions):
    plain = GET_BY_VALUE.split("    /**\n     * @brief Typed")[0].rstrip()
    info = compare(versions, TENSOR_PATH, tensor_text(GET_BY_VALUE), tensor_text(plain))
    assert_only_removal(
        info,
        "hipdnn_frontend::graph::TensorAttributes::get_pass_by_value",
        "template <typename T> std::optional<T> get_pass_by_value()",
    )


def test_template_header_spelling_does_not_split_an_out_of_class_definition(versions):
    """A member template declared in its class and defined outside it, with other parameter
    names and no default, keeps one identity, so removing neither is a removal."""
    in_class = (
        "struct Box\n{\n    template <typename T = int>\n    T get() const;\n};\n"
    )
    outside = "template <typename U>\nU Box::get() const\n{\n    return U{};\n}\n"
    path = f"{SDK}/Box.hpp"
    funcs = kinds(parse(versions, path, in_class + outside), "func")
    assert len({d.ident for d in funcs}) == 1
    assert_no_difference(
        compare(versions, path, in_class + outside, in_class + outside)
    )


# ---------------------------------------------------------------------------------------------
# (2) struct specializations parse as classes keyed by their arguments
# ---------------------------------------------------------------------------------------------

TRAITS = "hipdnn_plugin_sdk::"
MANAGER_ARGS = "<T,std::void_t<decltype(std::declval<T&>().getEngineManager())>>"
COPY_ARGS = (
    "<T,std::void_t<decltype(T::copyEngineIds(std::declval<int64_t*>(),"
    "std::declval<uint32_t>(),std::declval<uint32_t&>()))>>"
)


def test_sfinae_struct_specializations_are_class_declarations(versions):
    decls = parse(versions, TRAITS_PATH, traits_text(HAS_MANAGER, HAS_COPY))
    assert kinds(decls, "var") == []
    types = [(d.qname, d.key[1], d.scope) for d in kinds(decls, "type")]
    assert types == [
        (
            f"{TRAITS}HasGetEngineManager",
            "template <typename T, typename = void>",
            "public",
        ),
        (
            f"{TRAITS}HasGetEngineManager{MANAGER_ARGS}",
            "template <typename T>",
            "public",
        ),
        (
            f"{TRAITS}HasCopyEngineIds",
            "template <typename T, typename = void>",
            "public",
        ),
        (f"{TRAITS}HasCopyEngineIds{COPY_ARGS}", "template <typename T>", "public"),
    ]
    spec = kinds(decls, "type")[1]
    assert spec.ident == (spec.qname,)
    assert spec.display == (
        "template <typename T> struct HasGetEngineManager<T, std::void_t<decltype("
        "std::declval<T&>().getEngineManager())>> : std::true_type"
    )


def test_removed_sfinae_specialization_is_a_removal(versions):
    info = compare(
        versions,
        TRAITS_PATH,
        traits_text(HAS_MANAGER, HAS_COPY),
        traits_text(HAS_MANAGER, HAS_COPY.split("\n\n")[0]),
    )
    assert_only_removal(
        info, f"{TRAITS}HasCopyEngineIds{COPY_ARGS}", "HasCopyEngineIds<"
    )


# ---------------------------------------------------------------------------------------------
# (3) every definition of a macro is recorded
# ---------------------------------------------------------------------------------------------

EXPORT_VALUE = (
    '<empty> | __declspec(dllexport) | __attribute__((visibility("default")))'
)


def test_every_alternative_definition_of_a_macro_is_recorded(versions):
    code, macros, includes = versions.preprocess(EXPORT)
    assert macros == {"HIPDNN_PLUGIN_EXPORT": EXPORT_VALUE}
    assert includes == []
    assert "define" not in code
    macro = kinds(parse(versions, PLUGIN_API_PATH, EXPORT, True), "macro")
    assert [(d.qname, d.body) for d in macro] == [
        ("HIPDNN_PLUGIN_EXPORT", EXPORT_VALUE)
    ]


def test_single_definitions_keep_their_plain_value(versions):
    _, macros, _ = versions.preprocess(
        "#define HIPDNN_PLUGIN_ERROR_STRING_MAX_LENGTH 2048\n#define GUARD_H\n"
    )
    assert macros == {"HIPDNN_PLUGIN_ERROR_STRING_MAX_LENGTH": "2048"}


def test_changed_non_windows_define_is_a_macro_change(versions):
    hidden = EXPORT.replace('visibility("default")', 'visibility("hidden")')
    assert hidden != EXPORT
    info = compare(versions, PLUGIN_API_PATH, EXPORT, hidden, True)
    assert info["additions"] == [] and info["candidates"] == []
    assert [
        (c[0], c[1][0].qname, c[1][0].body, c[2][0].body) for c in info["changes"]
    ] == [
        (
            "macro-or-constant-changed",
            "HIPDNN_PLUGIN_EXPORT",
            EXPORT_VALUE,
            EXPORT_VALUE.replace("default", "hidden"),
        )
    ]


# ---------------------------------------------------------------------------------------------
# (4) an out-of-class operator definition keeps its class
# ---------------------------------------------------------------------------------------------

OPERATOR = "hipdnn_plugin_sdk::uhd::VectorHash::operator()"


def test_out_of_class_operator_definition_keeps_its_class(versions):
    funcs = kinds(parse(versions, TABLE_PATH, vector_hash_out_of_class()), "func")
    assert [(d.qname, d.name, d.ident[1:]) for d in funcs] == [
        (
            OPERATOR,
            "operator()",
            (("const std::vector<uint32_t>&",), ("const",), "", "", ""),
        )
    ] * 2
    assert funcs[0].ident == funcs[1].ident
    assert funcs[1].display.startswith("inline std::size_t VectorHash::operator()(")


def test_moving_an_out_of_class_operator_in_class_is_no_difference(versions):
    info = compare(
        versions, TABLE_PATH, vector_hash_out_of_class(), vector_hash_in_class()
    )
    assert_no_difference(info)


def test_removing_an_in_class_operator_is_a_removal(versions):
    emptied = in_namespace("hipdnn_plugin_sdk::uhd", "struct VectorHash\n{\n};")
    info = compare(versions, TABLE_PATH, vector_hash_in_class(), emptied)
    assert_only_removal(info, OPERATOR, "std::size_t operator()(")


def test_qualified_conversion_operator_keeps_its_class(versions):
    text = "struct Id\n{\n    operator std::string() const;\n};\n"
    text += "inline Id::operator std::string() const\n{\n    return {};\n}\n"
    funcs = kinds(parse(versions, f"{SDK}/Id.hpp", text), "func")
    assert [(d.qname, d.name) for d in funcs] == [
        ("Id::operator std::string", "operator std::string")
    ] * 2


# ---------------------------------------------------------------------------------------------
# (5) a declaration macro with no semicolon is a declaration
# ---------------------------------------------------------------------------------------------

REGISTER_LINES = REGISTER.split("\n")
REGISTER_NS = "hipdnn_data_sdk::utilities::HIPDNN_REGISTER_ENGINE"


def test_semicolon_free_macro_invocations_are_declarations(versions):
    decls = parse(versions, NAMES_PATH, names_text(*REGISTER_LINES))
    assert [(d.kind, d.qname, d.ident[1:], d.display) for d in decls] == [
        ("macro-call", REGISTER_NS, (engine,), f"HIPDNN_REGISTER_ENGINE({engine})")
        for engine in (
            "HIP_MLOPS_ENGINE",
            "HIPBLASLT_ENGINE",
            "MIOPEN_ENGINE",
            "MIOPEN_ENGINE_DETERMINISTIC",
            "ASM_SDPA_ENGINE",
            "HIP_FLASH2_ENGINE",
            "ROCKE_ENGINE",
        )
    ]


def test_removed_macro_invocation_is_a_removal(versions):
    info = compare(
        versions,
        NAMES_PATH,
        names_text(*REGISTER_LINES),
        names_text(*(line for line in REGISTER_LINES if "HIPBLASLT" not in line)),
    )
    assert_only_removal(info, REGISTER_NS, "HIPDNN_REGISTER_ENGINE(HIPBLASLT_ENGINE)")


def test_renamed_macro_invocation_is_reported(versions):
    info = compare(
        versions,
        NAMES_PATH,
        names_text(*REGISTER_LINES),
        names_text(
            *(line.replace("ROCKE_ENGINE", "ROCKE2_ENGINE") for line in REGISTER_LINES)
        ),
    )
    assert [c[0] for c in info["changes"]] == ["cxx-signature-changed"]
    assert info["changes"][0][1][0].display == "HIPDNN_REGISTER_ENGINE(ROCKE_ENGINE)"
    assert info["changes"][0][2][0].display == "HIPDNN_REGISTER_ENGINE(ROCKE2_ENGINE)"


def test_macro_invocation_with_braced_argument_is_a_declaration(versions):
    namespace = "hipdnn_flatbuffers_sdk::data_objects"
    decls = parse(versions, JSON_PATH, in_namespace(namespace, ENUM_MACRO))
    assert [(d.kind, d.qname, d.ident[1:]) for d in decls] == [
        (
            "macro-call",
            "hipdnn_flatbuffers_sdk::data_objects::HIPDNN_JSON_SERIALIZE_ENUM",
            (
                'ConvMode,{{ConvMode::UNSET,"UNSET"},{ConvMode::CONVOLUTION,"CONVOLUTION"},'
                '{ConvMode::CROSS_CORRELATION,"CROSS_CORRELATION"}}',
            ),
        )
    ]
    changed = ENUM_MACRO.replace('"CONVOLUTION"', '"CONV"')
    info = compare(
        versions,
        JSON_PATH,
        in_namespace(namespace, ENUM_MACRO),
        in_namespace(namespace, changed),
    )
    assert [c[0] for c in info["changes"]] == ["cxx-signature-changed"]


def test_macro_invocation_before_a_function_is_not_part_of_its_return_type(versions):
    text = in_namespace(
        "hipdnn_flatbuffers_sdk::data_objects",
        ENUM_MACRO
        + "\n\ninline void to_json(nlohmann::json& nodeJson, const data_objects::Node& node)\n"
        + "{\n}",
    )
    funcs = kinds(parse(versions, JSON_PATH, text), "func")
    assert [(d.name, d.key[2]) for d in funcs] == [("to_json", "void")]


def test_prefix_macro_on_the_line_of_its_declaration_is_not_a_declaration(versions):
    text = (
        "namespace n\n{\nHIPDNN_NODISCARD(1) inline int f()\n{\n    return 1;\n}\n}\n"
    )
    decls = parse(versions, f"{SDK}/Prefix.hpp", text)
    assert [(d.kind, d.qname) for d in decls] == [("func", "n::f")]
