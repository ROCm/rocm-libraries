# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compiler and HSACO resource gate for gfx950 3D scalarized split-KV reduce.

This module is intentionally not named ``test_*.py``. Ordinary pytest discovery
runs pure spec, IR, and dispatch checks in
``test_attention_tiled_3d_scalar_reduce.py``; CTest and
``library/tests/run_all.py`` invoke this gate explicitly after a single-shot
toolchain and HSACO-tool preflight.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import pytest
from rocke.analysis.isa import analyze_hsaco
from rocke.helpers.compile import compile_kernel

from kernels.common.attention_split_kv_reduce import split_kv_reduce_lds_bytes
from kernels.gfx950.attention_tiled_3d import (
    UnifiedAttentionReduceTiledSpec,
    build_unified_attention_reduce_tiled,
)
from tests.gates import find_hsaco_tool, require_explicit_gate_entrypoint

require_explicit_gate_entrypoint()

_ZERO_LDS_CASES: tuple[tuple[int, int], ...] = (
    (64, 64),
    (128, 16),
    (128, 64),
    (192, 32),
    (192, 64),
    (256, 16),
    (256, 32),
    (256, 64),
)
_OVER_64_CASES: tuple[int, ...] = (128, 256)
_EXPECTED_MANIFEST_DIGEST = (
    "960035c12a7c657177d88f684ed495393d3ba3f499f0a6ec96878878350d3929"
)


def _manifest_digest() -> str:
    payload = json.dumps(
        {"zero_lds": list(_ZERO_LDS_CASES), "over_64": list(_OVER_64_CASES)},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reduce_spec(
    *,
    head_size: int = 128,
    num_segments: int = 16,
    use_scalar_reduce: bool = False,
) -> UnifiedAttentionReduceTiledSpec:
    return UnifiedAttentionReduceTiledSpec(
        head_size=head_size,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        num_segments=num_segments,
        use_scalar_reduce=use_scalar_reduce,
    )


def _analyze_compiled(kernel, arch: str = "gfx950"):
    objdump = find_hsaco_tool("llvm-objdump", env_var="LLVM_OBJDUMP")
    readelf = find_hsaco_tool("llvm-readelf", env_var="LLVM_READELF")
    assert objdump is not None, "llvm-objdump must be validated by gate preflight"
    assert readelf is not None, "llvm-readelf must be validated by gate preflight"
    art = compile_kernel(kernel, arch=arch, capture_ir_text=False)
    with tempfile.NamedTemporaryFile(suffix=".hsaco") as fh:
        fh.write(bytes(art.hsaco))
        fh.flush()
        analysis = analyze_hsaco(
            Path(fh.name), objdump=objdump, readelf=readelf, keep_text=True
        )
    assert (
        analysis.resources.lds_bytes is not None
    ), "could not parse group_segment_fixed_size from HSACO"
    return analysis


def test_gate_manifest_is_stable():
    """Pin the compiled scalar-reduce matrix so cases are never silently dropped."""
    assert len(_ZERO_LDS_CASES) == 8
    assert len(set(_ZERO_LDS_CASES)) == len(_ZERO_LDS_CASES)
    assert len(_OVER_64_CASES) == 2
    assert len(set(_OVER_64_CASES)) == len(_OVER_64_CASES)
    assert _manifest_digest() == _EXPECTED_MANIFEST_DIGEST


@pytest.mark.parametrize("head_size, num_segments", _ZERO_LDS_CASES)
def test_scalar_reduce_compiled_hsaco_uses_zero_lds_and_stays_unrolled(
    head_size, num_segments
):
    """Verify compiled gfx950 HSACO allocates 0 B LDS, 0 scratch, and 0 conditional
    branches (fully unrolled Pass 3) across the num_segments <= 64 matrix."""
    off = _analyze_compiled(
        build_unified_attention_reduce_tiled(
            _reduce_spec(
                head_size=head_size,
                num_segments=num_segments,
                use_scalar_reduce=False,
            ),
            arch="gfx950",
        )
    )
    on = _analyze_compiled(
        build_unified_attention_reduce_tiled(
            _reduce_spec(
                head_size=head_size,
                num_segments=num_segments,
                use_scalar_reduce=True,
            ),
            arch="gfx950",
        )
    )
    assert off.resources.lds_bytes == split_kv_reduce_lds_bytes(num_segments)
    assert on.resources.lds_bytes == 0
    assert on.resources.scratch_bytes == 0
    assert on.isa.ds_read == 0
    assert on.isa.ds_write == 0
    assert on.objdump_text, "expected non-empty disassembly from analyze_hsaco"
    assert len(re.findall(r"\bs_cbranch_", on.objdump_text)) == 0


@pytest.mark.parametrize("head_size", _OVER_64_CASES)
def test_scalar_reduce_compiled_hsaco_over_64_segments_uses_lds(head_size):
    """Verify compiled gfx950 HSACO falls back to LDS with 0 scratch for num_segments > 64."""
    on = _analyze_compiled(
        build_unified_attention_reduce_tiled(
            _reduce_spec(head_size=head_size, num_segments=128, use_scalar_reduce=True),
            arch="gfx950",
        )
    )
    assert on.resources.lds_bytes == split_kv_reduce_lds_bytes(128)
    assert on.resources.scratch_bytes == 0
