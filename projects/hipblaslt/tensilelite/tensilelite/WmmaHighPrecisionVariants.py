# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FAST_ACCUM library variants of the gfx1250 8-bit float GEMM logic.

Each problem type has one logic file per variant, tuned on its own. The variant is
the ``WmmaHiPrec`` of the file's solutions, and the file name carries it as a suffix:

    0            Default, FAST_ACCUM 1                        <name>.yaml
    FlipNegate   FAST_ACCUM 0, uniform summation order off    <name>_WHPFN.yaml
    DoubleStep   FAST_ACCUM 0, uniform summation order on     <name>_WHPDS.yaml

Each variant has its own problem predicate and lazy library file, so one
variant's matching table never hides another's. Problem types outside this
scope get neither, and ignore the attribute.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

Variant = Union[int, str]

DEFAULT_VARIANT = 0
HIGH_PRECISION_VARIANTS = ("FlipNegate", "DoubleStep")
VARIANTS = (DEFAULT_VARIANT,) + HIGH_PRECISION_VARIANTS

# How the device library stores each variant; must match WmmaHiPrec in ContractionProblem.hpp.
_LIBRARY_VALUES = {variant: value for value, variant in enumerate(VARIANTS)}

# gfx1250-strict shares the ISA but gets only the Default kernels.
_VARIANT_ARCHITECTURE = "gfx1250"

_FILE_TAG = re.compile(r"_WHP[A-Z]+$")


def hasVariants(problemType, architecture: str) -> bool:
    """Whether a problem type is built once per variant.

    A pure function of the problem type and architecture name: every logic file of a type must
    agree, or requests for a variant would match only some of its tables.
    """
    return (
        architecture.split(":")[0] == _VARIANT_ARCHITECTURE
        and all(problemType["DataType%s" % tc].is8bitFloat() for tc in ("A", "B"))
        and not problemType["Sparse"]
    )


def fileVariant(
    solutions: List[Dict[str, Any]], fileDefaults: Optional[Dict[str, Any]], srcFile: str
) -> Variant:
    """The variant that a logic file of a type with variants holds.

    One file serves one variant: its table picks a solution by size alone.
    """
    default = (fileDefaults or {}).get("WmmaHiPrec", DEFAULT_VARIANT)
    found = sorted({s.get("WmmaHiPrec", default) for s in solutions}, key=str) or [default]
    if len(found) > 1:
        raise ValueError(f"{srcFile}: solutions of one file must share one WmmaHiPrec, found {found}")
    if found[0] not in VARIANTS:
        raise ValueError(
            f"{srcFile}: no FAST_ACCUM setting selects WmmaHiPrec {found[0]}; expected one of {VARIANTS}"
        )
    suffix = placeholderSuffix(found[0])
    tag = _FILE_TAG.search(Path(srcFile).stem)
    if (tag[0] if tag else "") != suffix:
        raise ValueError(
            f"{srcFile}: holds WmmaHiPrec {found[0]}, so its name must "
            + (f"end in {suffix}" if suffix else "not end in _WHP<variant>")
        )
    return found[0]


def checkNoVariant(
    solutions: List[Dict[str, Any]], fileDefaults: Optional[Dict[str, Any]], srcFile: str
) -> None:
    """Refuse precise kernels in a logic file of a type without variants.

    Its library serves every request, so they would also run for FAST_ACCUM 1.
    """
    default = (fileDefaults or {}).get("WmmaHiPrec", DEFAULT_VARIANT)
    values = {default} | {s.get("WmmaHiPrec", default) for s in solutions}
    found = sorted((v for v in values if v != DEFAULT_VARIANT), key=str)
    tag = _FILE_TAG.search(Path(srcFile).stem)
    if found or tag:
        raise ValueError(
            f"{srcFile}: this problem type and architecture have no FAST_ACCUM variants, but the file "
            + (f"holds WmmaHiPrec {found}" if found else f"is named {tag[0]}")
        )


def placeholderSuffix(variant: Optional[Variant]) -> str:
    """Lazy library and logic file name suffix: _WHP and the capitals of the variant, as in
    kernel names. The default keeps the name it always had."""
    return "_WHP" + re.sub("[^A-Z]", "", variant) if variant else ""


def libraryValue(variant: Variant) -> int:
    """The number that stands for the variant in the device library."""
    return _LIBRARY_VALUES[variant]


def checkKernelName(kernelName: str, variant: Variant, srcFile: str) -> None:
    """Fail the build rather than let two variants share one kernel."""
    if placeholderSuffix(variant) not in kernelName:
        raise ValueError(
            f"{srcFile}: the kernel of a WmmaHiPrec {variant} solution has no "
            f"{placeholderSuffix(variant)} in its name: {kernelName}"
        )
