# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP8 subtile characterization: host-pre-swizzled A.

Drives ``data/_designed/gfx950/mxf8_swizzle_subtile.yaml`` through the
config-driven emit harness. The mirror of ``test_mxf8_swizzleb_subtile_char.py``. Each family has a swizzled-A group and a
control group that differ only in ``SwizzleTensorA``:

  multi-DU     (DepthU 256, PGR1)  group 2 swizzled, group 1 control
  dual-period  (DepthU 128, PGR2)  group 5 swizzled, group 4 control

Target: the fp8 local-read arm for a pre-shuffled operand. fp8 needs two
ds_read_b128 per MFMA tile, so the linear offsets must be one wave-wide read
(1024 bytes) apart, not one MMA tile (2048 bytes) apart. The other operand has
to keep the fp8 block-swap LR offsets in the very same kernel, which is why the
checks below pin both sides per tensor. The global-read arms are the ones the
fp4 modules cover, with fp8 byte counts.

CPU-only. No GPU, no compile, no hardware access.
"""

import functools
import os
import re

import pytest

from config_harness import emit_kernels_from_config, golden_digest

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "mxf8_swizzle_subtile.yaml",
)

# (swizzled group, control group, DepthU) per family. Same solution parameters
# within a family, different A layout.
_MULTI_DU = (2, 1, 256)
_DUAL_PERIOD = (5, 4, 128)
_FAMILIES = (
    pytest.param(_MULTI_DU, id="multi_du"),
    pytest.param(_DUAL_PERIOD, id="dual_period"),
)

# fp8 is one byte per element, so a K window is DepthU bytes and the MFMA tile
# is 16 rows deep. Pre-shuffled, one DepthU step consumes 16 row fragments.
_ROWS_PER_BLOCK = 16

# Emitted markers of the pre-shuffled arms. These are the comments the emitters
# write, which keeps the test tied to the feature rather than to the full,
# compiler-dependent assembly text.
_PRESHUFFLE_MARKERS = (
    ("the aligned-row padding correction",
     r"// aligned pre-shuffled row"),
    ("the row-padding stride computation",
     r"// stride - DepthU"),
    ("the global-read offset correction",
     r"// pre-shuffled A GR\[\d+\] correction"),
    ("the row-block scaling of the buffer-load limit",
     r"// numLine \* stride \* \d+ \(row-block stride\)"),
    ("the row-block scaling of the tile offset",
     r"// pre-shuffled: scale by \d+ rows per block"),
    ("the tile-boundary buffer-load limit",
     r"// buffer_load limit for A \(pre-shuffled, tile-boundary\)"),
    ("the linear local-read offset",
     r"// A: linear pre-shuffled LR offset \d+"),
)

# The fp8 block-swap LR markers the unshuffled operand keeps.
_FP8_LR_MARKERS = ("col0 * 16", "offset[0]", "col1 * 16", "offset[1]")


@functools.lru_cache(maxsize=None)
def _emit(problem_index):
    """Emit one problem group. Cached: each call costs a full solution derivation."""
    return emit_kernels_from_config(
        _CONFIG, limit=8, arch=_ARCH,
        problem_index=problem_index, expected_fork_count=1,
    )


def _asm(problem_index):
    return "\n".join(src for _b, src, _e in _emit(problem_index))


@pytest.mark.parametrize("family", _FAMILIES)
def test_mxf8_swizzlea_emits_assembly(family):
    """The pre-swizzled-A config emits real gfx950 assembly, all err==0."""
    swizzled, _control, _depthu = family
    results = _emit(swizzled)
    assert len(results) == 1, f"expected 1 kernel, got {len(results)}"
    assert all(err == 0 for (_b, _s, err) in results), (
        f"some kernels failed: {[(b, e) for b, _s, e in results if e != 0]}"
    )
    for base, src, _err in results:
        assert len(src.splitlines()) > 100, f"kernel {base!r}: suspiciously short assembly"
        assert ".amdgcn_target" in src, f"kernel {base!r}: missing .amdgcn_target"
        assert "gfx950" in src, f"kernel {base!r}: wrong arch in assembly"
        assert base.startswith("Cijk_"), f"kernel {base!r}: unexpected basename prefix"


@pytest.mark.parametrize("family", _FAMILIES)
def test_control_emits_assembly(family):
    """The unshuffled control emits real gfx950 assembly, all err==0."""
    _swizzled, control, _depthu = family
    results = _emit(control)
    assert len(results) == 1, f"expected 1 kernel, got {len(results)}"
    assert all(err == 0 for (_b, _s, err) in results), (
        f"some kernels failed: {[(b, e) for b, _s, e in results if e != 0]}"
    )


@pytest.mark.parametrize("family", _FAMILIES)
def test_pre_shuffle_is_scoped_to_swizzled_a(family):
    """The pre-shuffled arms are built for swizzled A and for nothing else."""
    swizzled_asm = _asm(family[0])
    control_asm = _asm(family[1])

    for description, pattern in _PRESHUFFLE_MARKERS:
        assert re.search(pattern, swizzled_asm), (
            f"pre-swizzled-A assembly is missing {description}: /{pattern}/"
        )
        assert not re.search(pattern, control_asm), (
            f"unshuffled A assembly contains {description}: /{pattern}/"
        )


@pytest.mark.parametrize("family", _FAMILIES)
def test_pre_shuffle_applies_per_tensor(family):
    """Only A takes the pre-shuffled addressing; B keeps its stride-scaled form."""
    swizzled = _asm(family[0])
    control = _asm(family[1])

    assert "A: rowId * subIterKBytes" in swizzled, (
        "pre-shuffled A should address rows by the K-subtile, not by StrideA1J"
    )
    assert "A: rowId * stride" not in swizzled, (
        "pre-shuffled A still carries the stride-scaled row offset"
    )
    assert "B: rowId * stride" in swizzled, (
        "B is not pre-shuffled and must keep its stride-scaled row offset"
    )
    assert "B: rowId * subIterKBytes" not in swizzled, (
        "B is not pre-shuffled but took the pre-shuffled row addressing"
    )
    assert "A: rowId * stride" in control
    assert "A: rowId * subIterKBytes" not in control


@pytest.mark.parametrize("family", _FAMILIES)
def test_gr_pointer_advance_scales_by_row_block(family):
    """Pre-shuffled A advances its SRD a whole 16-row block per DepthU."""
    swizzled_group, control_group, depthu = family
    swizzled = _asm(swizzled_group)
    control = _asm(control_group)

    preshuffled = f"A: advance SRD by {depthu * _ROWS_PER_BLOCK} bytes"
    plain = f"B: advance SRD by {depthu} bytes"

    assert preshuffled in swizzled, (
        f"pre-shuffled A should advance by {depthu} * {_ROWS_PER_BLOCK} bytes"
    )
    assert plain in swizzled, "B is not pre-shuffled and should keep the plain advance"
    assert preshuffled not in control, "unshuffled A advanced by the pre-shuffled step"


@pytest.mark.parametrize("family", _FAMILIES)
def test_swizzled_a_uses_linear_lr_offsets(family):
    """The shuffled operand reads r * 1024 + lane * 16; the other keeps the fp8 swizzle.

    One ds_read_b128 covers 64 lanes * 16 bytes = 1024 bytes, so the second read
    of the 2048-byte fp8 MMA tile sits 0x400 above the first.
    """
    swizzled = _asm(family[0])
    control = _asm(family[1])

    assert re.search(r"v_add_u32 v\d+, 0x0, v\d+\s+// A: linear pre-shuffled LR offset 0", swizzled), (
        "pre-shuffled A read 0 should start at the lane offset"
    )
    assert re.search(r"v_add_u32 v\d+, 0x400, v\d+\s+// A: linear pre-shuffled LR offset 1", swizzled), (
        "pre-shuffled A read 1 should be one wave-wide read (0x400) above read 0"
    )
    assert "// B: linear pre-shuffled LR offset" not in swizzled, (
        "B is not pre-shuffled but took the linear local-read offset"
    )
    for marker in _FP8_LR_MARKERS:
        assert f"// B: {marker}" in swizzled, (
            f"unshuffled B lost its fp8 block-swap LR offset marker {marker!r}"
        )
        assert f"// A: {marker}" not in swizzled, (
            f"pre-shuffled A still carries the fp8 block-swap LR marker {marker!r}"
        )
        assert f"// A: {marker}" in control and f"// B: {marker}" in control, (
            f"the control should use the fp8 block-swap LR offsets on both operands: {marker!r}"
        )
    assert "// colIdB base" in swizzled, (
        "with A skipping the swizzle, colIdB must be seeded on its own"
    )
    assert "// colIdB base" not in control


@pytest.mark.parametrize("family", _FAMILIES)
def test_mxf8_swizzlea_golden(family, snapshot):
    """Order-invariant golden: pin {basename, err} for the pre-swizzled-A kernels."""
    assert golden_digest(_emit(family[0])) == snapshot
