# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Source-level contracts of the gfx950 CDNA backward kernel modules, checked without importing flydsl or numpy.

The modules import flydsl at the top, so they are read with `ast`: the fp32 slab-span helpers are plain integer functions and run from their parsed
definitions, and the compile-hint dicts are read from their literals.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.quick

CDNA = (
    Path(__file__).resolve().parents[1]
    / "kernels_src"
    / "kernels"
    / "attention_bwd_cdna"
)

GROW_REGION = "grow-region-complexity-budget"


def _tree(file: str) -> ast.Module:
    return ast.parse((CDNA / file).read_text(), filename=file)


def test_fp32_slab_span_rounds_to_4():
    """The padded fp32 slab bound is ceil4(hdim): below ceil8 for D % 8 in 1..4, equal to it for D % 8 in 5..7 and 0."""
    wanted = {"slab_span", "check_slab_span"}
    body = []
    for node in _tree("fmha_f32_common_gfx950.py").body:
        is_limit = (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "SLAB_SPAN_LIMIT"
        )
        if is_limit or (isinstance(node, ast.FunctionDef) and node.name in wanted):
            body.append(node)
    assert (
        len(body) == 3
    ), "SLAB_SPAN_LIMIT, slab_span and check_slab_span are not all module-level definitions"
    namespace: dict = {}
    exec(
        compile(
            ast.Module(body=body, type_ignores=[]), "fmha_f32_common_gfx950.py", "exec"
        ),
        namespace,
    )
    slab_span = namespace["slab_span"]
    check_slab_span = namespace["check_slab_span"]

    class _Ops:
        i64 = staticmethod(int)
        sel = staticmethod(lambda p, a, b: a if p else b)

    lim = namespace["SLAB_SPAN_LIMIT"]
    for d in range(1, 65):
        want = (d + 3) // 4 * 4
        assert slab_span(_Ops, 5, 64, d) == 4 * 64 + want
        assert slab_span(_Ops, 0, 64, d) == 0
        check_slab_span("x", 2, lim - want - 1, d)
        with pytest.raises(ValueError):
            check_slab_span("x", 2, lim - want, d)


def _carries_budget(file: str) -> bool:
    """Whether the module's `_COMPILE_HINTS` value spells the grow-region budget option set to 1."""
    for node in _tree(file).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_COMPILE_HINTS" for t in node.targets
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Dict):
                    for key, value in zip(sub.keys, sub.values):
                        if (
                            isinstance(key, ast.Constant)
                            and key.value == GROW_REGION
                            and isinstance(value, ast.Constant)
                            and value.value == 1
                        ):
                            return True
            return False
    raise AssertionError(f"{file} has no module-level _COMPILE_HINTS")


@pytest.mark.parametrize(
    "file, expected",
    [
        ("fmha_bwd_dq_gfx950.py", True),
        ("fmha_bwd_merged_gfx950.py", True),
        ("fmha_bwd_dkdv_gfx950.py", False),
    ],
)
def test_grow_region_budget_is_set_on_the_dq_and_merged_modules_only(file, expected):
    assert _carries_budget(file) is expected
