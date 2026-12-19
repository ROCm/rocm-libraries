# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Read the enums in hipBLASLt's public headers, and the list of values the bindings leave out.

The coverage tests use it on the headers the bindings were built against, after the real
preprocessor has run. It uses only the standard library and never imports hipblaslt._core.
"""

from __future__ import annotations

import re
from typing import Callable

__all__ = [
    "ALLOWED_MISSING",
    "parse_enums",
]


# Values the bindings deliberately don't bind, keyed by the C enum's name. Only two kinds belong
# here: sentinels that grow whenever a value is added, and values the header marks "not supported
# yet". hipDataType and hipblasComputeType_t also list the HIP types hipBLASLt doesn't accept,
# because those enums belong to HIP and hipBLAS, not to hipBLASLt. Those entries follow
# hipBLASLt's sources, not its headers, so no test notices when it starts accepting one: the change
# that adds support for a type or compute type removes its entry here, and binds it.
_SENTINEL = "a sentinel; it grows whenever a value is added"
_NOT_YET = 'the header marks it "Not supported yet"'
_COMPLEX = "a complex type; hipBLASLt doesn't accept complex matrices"
_UNSUPPORTED_TYPE = "hipBLASLt doesn't accept this type"
_UNSUPPORTED_COMPUTE = (
    "hipBLASLt's compute-type handling (library/src/amd_detail) doesn't accept it"
)
ALLOWED_MISSING: dict[str, dict[str, str]] = {
    "hipblasLtMatmulDescAttributes_t": {
        "HIPBLASLT_MATMUL_DESC_MAX": _SENTINEL,
        "HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED": (
            "not an attribute: it marks where the experimental attributes in "
            "hipblaslt-experimental.h start, and hipBLASLt refuses it"
        ),
    },
    "hipblasLtMatmulPreferenceAttributes_t": {"HIPBLASLT_MATMUL_PREF_MAX": _SENTINEL},
    "hipblasLtInt4Encoding_t": {"HIPBLASLT_INT4_ENCODING_END_EXT": _SENTINEL},
    "hipblasLtMatmulMatrixScale_t": {
        "HIPBLASLT_MATMUL_MATRIX_SCALE_END": _SENTINEL,
        **{
            f"HIPBLASLT_MATMUL_MATRIX_SCALE_{v}": _NOT_YET
            for v in (
                "VEC16_UE4M3",
                "VEC128_32F",
                "BLK128x128_32F",
                "VEC16_UE8M0_EXT",
                "VEC32_UE4M3_EXT",
                "VEC16_UE5M3_EXT",
                "VEC32_UE5M3_EXT",
            )
        },
    },
    "hipblasComputeType_t": {
        f"HIPBLAS_COMPUTE_{v}": _UNSUPPORTED_COMPUTE
        for v in (
            "16F_PEDANTIC",
            "32F_PEDANTIC",
            "64F_PEDANTIC",
            "32I_PEDANTIC",
            "32F_FAST_8F_FNUZ",
            "32F_FAST_8BF_FNUZ",
            "32F_FAST_8F8BF_FNUZ",
            "32F_FAST_8BF8F_FNUZ",
        )
    },
    "hipDataType": {
        **{
            f"HIP_C_{t}": _COMPLEX
            for t in (
                "32F",
                "64F",
                "16F",
                "8I",
                "8U",
                "32I",
                "32U",
                "16BF",
                "4I",
                "4U",
                "16I",
                "16U",
                "64I",
                "64U",
            )
        },
        **{
            f"HIP_R_{t}": _UNSUPPORTED_TYPE
            for t in ("8U", "32U", "4U", "16I", "16U", "64I", "64U")
        },
        "HIP_R_8F_UE8M0": "hipBLASLt takes UE8M0 scales through ScaleMode, not as a matrix type",
    },
}

# Every enum definition starts with the keyword and ends its head at the body's brace, whatever
# its form: `typedef enum [tag] {...} name;`, `enum [class|struct] name [: type] {...};`.
_ENUM_START = re.compile(r"\b(?P<typedef>typedef\s+)?enum\b(?P<head>[^;{}]*)\{")
_ATTRIBUTES = re.compile(
    r"__attribute__\s*\(\(.*?\)\)|\[\[.*?\]\]|__declspec\s*\(.*?\)", re.S
)
_BASE = re.compile(r"(?<!:):(?!:)")
_IDENT = re.compile(r"[A-Za-z_]\w*")
# The first declarator after a typedef's closing brace, past any attributes.
_TYPEDEF_NAME = re.compile(
    r"\s*(?:(?:__attribute__\s*\(\(.*?\)\)|\[\[.*?\]\]|__declspec\s*\(.*?\))\s*)*"
    r"(?P<name>[A-Za-z_]\w*)\s*[;,]",
    re.S,
)
_ENTRY = re.compile(r"\s*(?P<name>[A-Za-z_]\w*)\s*(?:=.*)?", re.S)


def _enum_name(typedef: bool, head: str, after: str) -> str | None:
    if typedef:
        m = _TYPEDEF_NAME.match(after)
        return m.group("name") if m else None
    tag = [
        t
        for t in _IDENT.findall(_BASE.split(_ATTRIBUTES.sub("", head), 1)[0])
        if t not in ("class", "struct")
    ]
    return tag[-1] if tag else None


def parse_enums(
    text: str, select: Callable[[str], bool] | None = None
) -> dict[str, list[str]]:
    """The enumerator names of every named enum, by type name: `typedef enum`, `enum class`,
    `enum struct` and plain `enum`, with or without an underlying type.

    `text` is preprocessed C or C++, so it has no comments or preprocessor conditions. Values
    aren't read: the bindings take theirs from the compiled enumerators.

    `select` limits the result to the enums it accepts by name. Preprocessed text includes the
    C++ standard library's enums, which this parser may not read; an enum that `select` accepts
    must parse, or this raises. Every definition is found by its `enum` keyword, so one the
    parser can't read is an error rather than a silent omission.
    """
    enums: dict[str, list[str]] = {}
    for m in _ENUM_START.finditer(text):
        end = text.find("}", m.end())
        if end < 0:
            continue
        body = text[m.end() : end]
        name = _enum_name(bool(m.group("typedef")), m.group("head"), text[end + 1 :])
        if name is None or (select is not None and not select(name)):
            continue
        if "{" in body:
            raise ValueError(f"can't read the body of {name}")
        names = []
        for entry in body.split(","):
            if not entry.strip():
                continue
            em = _ENTRY.fullmatch(entry)
            if not em:
                raise ValueError(f"can't read enumerator {entry.strip()!r} in {name}")
            names.append(em.group("name"))
        enums[name] = names
    return enums
