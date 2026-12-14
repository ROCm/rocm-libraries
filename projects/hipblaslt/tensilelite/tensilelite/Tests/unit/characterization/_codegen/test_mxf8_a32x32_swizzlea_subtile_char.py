# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP8 subtile characterization: host-pre-swizzled A with the 2D A scale.

Drives ``data/_designed/gfx950/mxf8_a32x32_swizzle_subtile.yaml`` through the
config-driven emit harness. The pre-shuffle only permutes the fp8 A data, so on top of
``test_mxf8_swizzlea_subtile_char.py`` this module pins that the 2D A scale (MXBlockA
[32, 32], scale mode 1020) stays untouched by the swizzle. Each family has four groups,
all with the same solution parameters:

  swizzled 1020, control 1020 (no swizzle), swizzled 1001 (MXBlockA 32), control 1001

  multi-DU     (DepthU 256, PGR1, PLR1)  groups 0-3
  dual-period  (DepthU 128, PGR2, PLR1)  groups 4-7
  PLR2         (DepthU 256, PGR2, PLR2)  groups 8-11
  odd tile     (3x3 wave tile)           groups 12-15

Groups 16-20 pin the derivation outcomes that keep the swizzle away from the 2D A scale kernels
that cannot be built (LocalSplitU, PrefetchLocalRead 3), and the DepthU 512 groups that the
swizzle accepts.

CPU-only. No GPU, no compile, no hardware access.
"""

import functools
import os
import re
from collections import Counter

import pytest

from config_harness import emit_kernels_from_config, golden_digest, solutions_from_config
from test_mxf8_swizzlea_subtile_char import _FP8_LR_MARKERS, _PRESHUFFLE_MARKERS

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "mxf8_a32x32_swizzle_subtile.yaml",
)

# First group of each family; the four groups of a family follow in this order.
_SWIZZLED_1020, _CONTROL_1020, _SWIZZLED_1001, _CONTROL_1001 = range(4)
_FAMILIES = (
    pytest.param(0, id="multi_du"),
    pytest.param(4, id="dual_period"),
    pytest.param(8, id="plr2"),
    pytest.param(12, id="odd_tile"),
)

# Rejection groups.
_DU512_LSU1, _DU512_LSU2, _DU256_LSU2, _DU512_LSU2_UNSWIZZLED, _PLR3 = range(16, 21)

_LSU_DEPTHU = "reject: UseSubtileImpl=1 support only DepthU multiple of 2 * MatrixInstK * LocalSplitU"

# Comments of the A scale emitters. The swizzle must not add or remove any of them. The
# pre-shuffle marker "pre-shuffled: scale by N rows per block" is about the data, not the scale.
_A_SCALE_COMMENT = re.compile(r"MXS[AB]|scale[AB]|for scale")


@functools.lru_cache(maxsize=None)
def _emit(problem_index):
    """Emit one problem group. Cached: each call costs a full solution derivation."""
    return emit_kernels_from_config(
        _CONFIG, limit=8, arch=_ARCH,
        problem_index=problem_index, expected_fork_count=1,
    )


def _asm(problem_index):
    results = _emit(problem_index)
    assert len(results) == 1, f"expected 1 kernel, got {len(results)}"
    base, src, err = results[0]
    assert err == 0, f"kernel {base!r} failed to emit: {err}"
    return src


def _comments(asm):
    """Multiset of the assembly comments with every number replaced by N."""
    comments = (line.split("//", 1)[1].strip() for line in asm.splitlines() if "//" in line)
    return Counter(re.sub(r"\d+", "N", comment) for comment in comments)


def _swizzle_delta(swizzled_group, control_group):
    """Comments the swizzle adds and removes, as (added, removed) multisets."""
    swizzled, control = _comments(_asm(swizzled_group)), _comments(_asm(control_group))
    return swizzled - control, control - swizzled


@pytest.mark.parametrize("variant", (_SWIZZLED_1020, _CONTROL_1020), ids=("swizzled", "control"))
@pytest.mark.parametrize("family", _FAMILIES)
def test_emits_assembly(family, variant):
    """The 2D A scale kernels, swizzled or not, emit real gfx950 assembly."""
    results = _emit(family + variant)
    assert len(results) == 1, f"expected 1 kernel, got {len(results)}"
    for base, src, err in results:
        assert err == 0, f"kernel {base!r} failed to emit: {err}"
        assert len(src.splitlines()) > 100, f"kernel {base!r}: suspiciously short assembly"
        assert ".amdgcn_target" in src and "gfx950" in src, f"kernel {base!r}: wrong target"
        assert base.startswith("Cijk_"), f"kernel {base!r}: unexpected basename prefix"
        assert "MXAE8B32x32" in base, f"kernel {base!r}: not a 2D A scale kernel"


@pytest.mark.parametrize("family", _FAMILIES)
def test_pre_shuffle_is_scoped_to_swizzled_a(family):
    """The pre-shuffled arms are in the swizzled 1020 kernel and not in the control."""
    swizzled = _asm(family + _SWIZZLED_1020)
    control = _asm(family + _CONTROL_1020)

    for description, pattern in _PRESHUFFLE_MARKERS:
        assert re.search(pattern, swizzled), f"swizzled assembly is missing {description}: /{pattern}/"
        assert not re.search(pattern, control), f"control assembly contains {description}: /{pattern}/"


@pytest.mark.parametrize("family", _FAMILIES)
def test_swizzled_a_uses_linear_lr_offsets(family):
    """A reads linearly one wave-wide read (0x400) apart while B keeps the fp8 block swap."""
    swizzled = _asm(family + _SWIZZLED_1020)
    control = _asm(family + _CONTROL_1020)

    assert re.search(r"v_add_u32 v\d+, 0x0, v\d+\s+// A: linear pre-shuffled LR offset 0", swizzled)
    assert re.search(r"v_add_u32 v\d+, 0x400, v\d+\s+// A: linear pre-shuffled LR offset 1", swizzled)
    assert "// B: linear pre-shuffled LR offset" not in swizzled
    for marker in _FP8_LR_MARKERS:
        assert f"// B: {marker}" in swizzled, f"unshuffled B lost the fp8 LR marker {marker!r}"
        assert f"// A: {marker}" not in swizzled, f"pre-shuffled A kept the fp8 LR marker {marker!r}"
        assert f"// A: {marker}" in control and f"// B: {marker}" in control, (
            f"the control should use the fp8 block-swap LR offsets on both operands: {marker!r}"
        )


@pytest.mark.parametrize("family", _FAMILIES)
def test_swizzle_leaves_the_a_scale_unchanged(family):
    """No A scale comment is added or removed by the swizzle."""
    added, removed = _swizzle_delta(family + _SWIZZLED_1020, family + _CONTROL_1020)

    assert added and removed, "the swizzle should change the assembly"
    for name, delta in (("added", added), ("removed", removed)):
        scale = [comment for comment in delta if _A_SCALE_COMMENT.search(comment)]
        assert not scale, f"the swizzle {name} A scale comments: {scale}"


@pytest.mark.parametrize("family", _FAMILIES)
def test_swizzle_delta_is_independent_of_the_scale_mode(family):
    """The swizzle changes the same comments with the 2D A scale (1020) as with the 1D one (1001)."""
    delta_1020 = _swizzle_delta(family + _SWIZZLED_1020, family + _CONTROL_1020)
    delta_1001 = _swizzle_delta(family + _SWIZZLED_1001, family + _CONTROL_1001)

    assert delta_1020 == delta_1001


@pytest.mark.parametrize("family", _FAMILIES)
def test_swizzled_kernel_keeps_the_2d_a_scale_geometry(family):
    """The 2D A scale lane mapping is in the swizzled 1020 kernel and not in the 1001 one."""
    swizzled_1020 = _asm(family + _SWIZZLED_1020)
    swizzled_1001 = _asm(family + _SWIZZLED_1001)

    for marker in ("scaleA: c = laneId / ", "scaleA: lrOffset = c * "):
        assert marker in swizzled_1020, f"swizzled 2D A scale lost {marker!r}"
        assert marker not in swizzled_1001, f"1D A scale unexpectedly has {marker!r}"
    assert "scaleA: lrOffset = laneId * " in swizzled_1001
    assert "scaleA: lrOffset = laneId * " not in swizzled_1020


def _derive(problem_index, monkeypatch, capsys):
    """Derive one group serially, returning its surviving solutions and rejection messages."""
    import tensilelite.BenchmarkProblems as benchmark_problems

    monkeypatch.setattr(
        benchmark_problems, "ParallelMap2",
        lambda function, objects, *_args, **_kwargs: [function(*args) for args in objects],
    )
    solutions = solutions_from_config(_CONFIG, arch=_ARCH, problem_index=problem_index)
    rejections = {
        line.strip() for line in capsys.readouterr().out.splitlines() if line.startswith("reject:")
    }
    return solutions, rejections


@pytest.mark.parametrize("group", (_DU512_LSU1, _DU512_LSU2), ids=("lsu1", "lsu2"))
def test_swizzle_accepts_depthu_512(group, monkeypatch, capsys):
    """The pre-shuffled K step rides soffset past offset12, so DepthU 512 is valid."""
    solutions, rejections = _derive(group, monkeypatch, capsys)

    assert len(solutions) == 1
    assert not rejections


def test_local_split_u_needs_a_depthu_multiple(monkeypatch, capsys):
    """LocalSplitU 2 needs DepthU 512, whatever the swizzle."""
    solutions, rejections = _derive(_DU256_LSU2, monkeypatch, capsys)

    assert not solutions
    assert rejections == {_LSU_DEPTHU}


def test_local_split_u_depthu_512_is_valid_without_the_swizzle(monkeypatch, capsys):
    """The same LocalSplitU 2, DepthU 512 solution without the swizzle is valid."""
    solutions, rejections = _derive(_DU512_LSU2_UNSWIZZLED, monkeypatch, capsys)

    assert len(solutions) == 1
    assert not rejections


def test_prefetch_local_read_3_is_rejected(monkeypatch, capsys):
    """DepthU 256 has too few LoopIters to prefetch three iterations."""
    solutions, rejections = _derive(_PLR3, monkeypatch, capsys)

    assert not solutions
    assert rejections
    assert all("not enough LoopIters" in rejection for rejection in rejections)


@pytest.mark.parametrize("family", _FAMILIES)
def test_golden(family, snapshot):
    """Order-invariant golden: pin {basename, err} for the swizzled 1020 kernels."""
    assert golden_digest(_emit(family + _SWIZZLED_1020)) == snapshot
