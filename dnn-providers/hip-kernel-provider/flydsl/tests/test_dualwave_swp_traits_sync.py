# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Contract tests for DualwaveSwpTraits (80-field layout) and dualwave ABI sync.

Verifies without requiring ``flydsl`` installed:
1. ``DualwaveSwpTraits`` in ``attention_cdna/flash_attn_utils.py`` has 80 fields and
   matches the verbatim copy in ``attention_bwd_cdna/flyc_polyfill.py`` field-for-field
   (names, types, order; ``attention_rdna4/flyc_polyfill.py`` intentionally remains at
   78 fields for RDNA4).
2. ``_sdpa_cdna_build._PARAMS["dualwave"]`` matches the ``@flyc.kernel`` parameter
   list of ``flash_attn_dualwave_swp_gfx950_kernel`` in
   ``attention_cdna/flash_attn_gfx950.py`` field-for-field (names and types).
3. ``FlydslSdpaCdnaCommon.hpp`` ``dualwaveSignature()`` tensor/scalar counts match
   ``_sdpa_cdna_build._PARAMS["dualwave"]``.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from dataclasses import fields
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
KERN = FLYDSL / "kernels_src/kernels"
PACKS = FLYDSL.parent / "src/engines/kernel_ingestor_engine/packs"

sys.path.insert(0, str(FLYDSL))
from generators import _sdpa_cdna_build as cdna_build  # noqa: E402

pytestmark = pytest.mark.quick


def _parse_dualwave_swp_traits_fields(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DualwaveSwpTraits":
            out: list[tuple[str, str]] = []
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    out.append((stmt.target.id, ast.unparse(stmt.annotation)))
            return out
    raise AssertionError(f"DualwaveSwpTraits not found in {path}")


def _import_polyfill(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_dualwave_kernel_params(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    kind_map = {
        "fx.Tensor": "tensor",
        "fx.Int32": "i32",
        "fx.Float32": "f32",
    }
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "flash_attn_dualwave_swp_gfx950_kernel"
        ):
            params: list[tuple[str, str]] = []
            for arg in node.args.args:
                assert arg.annotation is not None, f"missing annotation on {arg.arg}"
                ann = ast.unparse(arg.annotation)
                assert ann in kind_map, f"unexpected annotation {ann!r} on {arg.arg}"
                params.append((arg.arg, kind_map[ann]))
            return params
    raise AssertionError(f"flash_attn_dualwave_swp_gfx950_kernel not found in {path}")


def test_dualwave_swp_traits_80_fields_match_polyfill() -> None:
    utils_path = KERN / "attention_cdna/flash_attn_utils.py"
    upstream_fields = _parse_dualwave_swp_traits_fields(utils_path)
    assert len(upstream_fields) == 80

    polyfill_path = KERN / "attention_bwd_cdna/flyc_polyfill.py"
    mod = _import_polyfill(polyfill_path)
    assert len(fields(mod.DualwaveSwpTraits)) == 80
    local_fields = _parse_dualwave_swp_traits_fields(polyfill_path)
    assert (
        local_fields == upstream_fields
    ), f"attention_bwd_cdna/flyc_polyfill.py drifted from {utils_path}"

    from dataclasses import make_dataclass

    drifted = make_dataclass(
        "DriftedTraits",
        [(name, int) for name, _ in upstream_fields[:-1]],
    )
    with pytest.raises(AssertionError, match="drifted"):
        mod.assert_dualwave_swp_traits_equivalent(drifted)


def test_dualwave_kernel_params_match_build_table() -> None:
    gfx950_path = KERN / "attention_cdna/flash_attn_gfx950.py"
    kernel_params = _parse_dualwave_kernel_params(gfx950_path)
    build_params = list(cdna_build._PARAMS["dualwave"])
    assert kernel_params == build_params


def test_dualwave_cpp_signature_counts_match_build_table() -> None:
    common_hpp = (PACKS / "FlydslSdpaCdnaCommon.hpp").read_text()
    match = re.search(
        r"dualwaveSignature\(\)\s*\{.*?signatureOf\(\{(\{.*?\})\}\)",
        common_hpp,
        re.DOTALL,
    )
    assert (
        match is not None
    ), "dualwaveSignature() not found in FlydslSdpaCdnaCommon.hpp"
    pairs = re.findall(r"\{(\d+),\s*(true|false)\}", match.group(1))
    cpp_tensors = sum(int(count) for count, is_tensor in pairs if is_tensor == "true")
    cpp_scalars = sum(int(count) for count, is_tensor in pairs if is_tensor == "false")

    build_params = cdna_build._PARAMS["dualwave"]
    py_tensors = sum(1 for _, kind in build_params if kind == "tensor")
    py_scalars = sum(1 for _, kind in build_params if kind != "tensor")

    assert cpp_tensors == py_tensors
    assert cpp_scalars == py_scalars
