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
    "hipblasLtMatmulDescAttributes_t": {"HIPBLASLT_MATMUL_DESC_MAX": _SENTINEL},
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

_ENUM = re.compile(
    r"typedef\s+enum(?:\s+\w+)?\s*\{(?P<body>[^{}]*)\}\s*(?P<name>\w+)\s*;"
    r"|enum\s+class\s+(?P<cname>\w+)(?:\s*:\s*[\w:]+)?\s*\{(?P<cbody>[^{}]*)\}\s*;"
)
_ENTRY = re.compile(r"\s*(?P<name>[A-Za-z_]\w*)\s*(?:=.*)?", re.S)


def parse_enums(
    text: str, select: Callable[[str], bool] | None = None
) -> dict[str, list[str]]:
    """The enumerator names of every `typedef enum` and `enum class`, by type name.

    `text` is preprocessed C or C++, so it has no comments or preprocessor conditions. Values
    aren't read: the bindings take theirs from the compiled enumerators.

    `select` limits the result to the enums it accepts by name. Preprocessed text includes the
    C++ standard library's enums, which this parser may not read; an enum that `select` accepts
    must parse, or this raises.
    """
    enums: dict[str, list[str]] = {}
    for m in _ENUM.finditer(text):
        name = m.group("name") or m.group("cname")
        if select is not None and not select(name):
            continue
        body = m.group("body") if m.group("name") else m.group("cbody")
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
