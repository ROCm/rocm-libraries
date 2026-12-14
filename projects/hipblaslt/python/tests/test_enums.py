# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every public enum value is bound.

The headers are the ones the bindings were built against (in CI, the pinned nightly's), read after
the real preprocessor has run. A nightly that adds a value fails here until it's bound, on the PR
that bumps the pin.
"""

import os
import subprocess
import tempfile

import pytest

import hipblaslt
from hipblaslt import _build_info
from hipblaslt._coverage import ALLOWED_MISSING, parse_enums

_HEADERS = ["hipblaslt/hipblaslt.h", "hipblaslt/hipblaslt-ext.hpp"]


def _preprocess() -> str:
    # hipblas-common and HIP can each live in a different prefix from hipBLASLt (invoke build
    # --python). HIP's come last, since its prefix may hold an older hipBLASLt.
    includes = [_build_info.INCLUDE_DIR, _build_info.HIPBLAS_COMMON_INCLUDE_DIR]
    includes += _build_info.HIP_INCLUDE_DIRS
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "headers.cpp")
        with open(src, "w", encoding="utf-8") as f:
            f.writelines(f"#include <{h}>\n" for h in _HEADERS)
        cmd = [_build_info.CXX_COMPILER, "-E", "-P", "-x", "c++", "-std=c++17"]
        cmd += ["-D__HIP_PLATFORM_AMD__=1", *(f"-I{d}" for d in includes), src]
        out = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    assert (
        out.returncode == 0
    ), f"preprocessing failed: {' '.join(cmd)}\n{out.stderr[-3000:]}"
    return out.stdout


def _owned(name: str) -> bool:
    """The enums the bindings own: every hipblasLt* enum (so a new one is caught), hipBLAS's
    common enums, the extension API's GemmType, and HIP's hipDataType."""
    return name.startswith("hipblasLt") or name in {
        "hipblasStatus_t",
        "hipblasOperation_t",
        "hipblasComputeType_t",
        "GemmType",
        "hipDataType",
    }


HEADER_ENUMS = parse_enums(_preprocess(), select=_owned)
REGISTRY = hipblaslt._core._enum_registry()
_OURS = sorted(HEADER_ENUMS)
_SOURCE = f"the headers in {_build_info.INCLUDE_DIR}"


def test_headers_were_found_and_parsed():
    # Guards against a preprocessing or parsing problem that makes the coverage test vacuous.
    for name in (
        "hipblasLtEpilogue_t",
        "hipblasLtMatmulDescAttributes_t",
        "hipDataType",
        "GemmType",
    ):
        assert len(HEADER_ENUMS[name]) >= 2, f"{name} in {_SOURCE}"
    assert len(_OURS) >= 17


@pytest.mark.parametrize("c_enum", _OURS)
def test_every_value_is_bound_or_allowed(c_enum):
    bound = REGISTRY.get(c_enum, [])
    allowed = ALLOWED_MISSING.get(c_enum, {})
    missing = [
        name
        for name in HEADER_ENUMS[c_enum]
        if name not in bound and name not in allowed
    ]
    assert not missing, (
        f"{c_enum} in {_SOURCE} has values the bindings don't bind: {missing}. Add an ENUM_VALUE(...) line for each to "
        "projects/hipblaslt/python/csrc/enums.cpp, or add it to ALLOWED_MISSING in "
        "src/hipblaslt/_coverage.py with a reason."
    )


@pytest.mark.parametrize("c_enum", sorted(REGISTRY))
def test_bound_values_are_in_their_header_enum(c_enum):
    # The compiler checks each value's number and type; this checks the C enum name each binding
    # is registered under.
    stray = set(REGISTRY[c_enum]) - set(HEADER_ENUMS[c_enum])
    assert not stray, f"{c_enum} in {_SOURCE} has no values {sorted(stray)}"


def test_allow_list_entries_have_reasons_and_exist():
    for c_enum, values in ALLOWED_MISSING.items():
        for name, reason in values.items():
            assert reason.strip(), f"{c_enum}.{name} has no reason"
            if c_enum in HEADER_ENUMS:
                assert (
                    name in HEADER_ENUMS[c_enum]
                ), f"{c_enum}.{name} isn't in the header"
            assert name not in REGISTRY.get(
                c_enum, []
            ), f"{c_enum}.{name} is allow-listed and bound"
