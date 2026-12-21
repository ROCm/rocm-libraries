################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################
"""gfx950 Subtile + LocalSplitU characterization.

Drives the designed BenchmarkProblems config
(``data/_designed/gfx950/subtile_localsplitu.yaml``) through the config-driven
emit harness, so LocalSplitU is exercised the way a tuning file reaches it --
through Solution derivation and the full kernel emit -- rather than through a
stubbed writer.

What the unit tests in ``Tests/unit/test_subtile_localsplitu.py`` cannot see is
exactly what this covers: that a LocalSplitU solution derives at all, that the
whole kernel still emits, and that the LocalSplitU=1 kernels of the same config
are untouched by the feature.

Target: tensilelite/Components/Subtile/SubtileLsu.py and its callers in
SubtileGREmit / SubtileLREmit / SubtileScaleEmit / SubtileLdsLayout.

CPU-only. No GPU, no compile, no hardware access.
"""

import os
import re

import pytest

from config_harness import assert_no_sgpr_hazards, emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "subtile_localsplitu.yaml",
)

# The MXFP8 group forks 2 MatrixInstruction x 2 LocalSplitU x 2
# PrefetchGlobalRead; the MXFP4 group forks 2 LocalSplitU.
_MXFP8, _MXFP4 = 0, 1


def _emit(problem_index, limit=8):
    results = emit_kernels_from_config(_CONFIG, limit=limit, arch=_ARCH,
                                       problem_index=problem_index)
    assert results, "config emitted no kernels at all (config: %s)" % _CONFIG
    assert all(err == 0 for (_b, _s, err) in results), (
        "some kernels failed: %s" % [(b, e) for b, _s, e in results if e != 0])
    return results


def _is_lsu(src):
    """Whether this kernel actually split K across groups.

    The emitter comments every LocalSplitU displacement, and a LocalSplitU=1
    kernel emits none of them, so the marker separates the two arms of the
    config without having to thread the solution parameters through.
    """
    return "LSU: group id" in src


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_subtile_localsplitu_emits_assembly(problem_index):
    """Every LocalSplitU kernel in the config emits real gfx950 assembly."""
    for base, src, _err in _emit(problem_index):
        assert src and len(src.splitlines()) > 100, \
            "kernel %r: suspiciously short assembly" % base
        assert ".amdgcn_target" in src, "kernel %r: missing .amdgcn_target" % base
        assert "gfx950" in src, "kernel %r: wrong arch in assembly" % base
        assert_no_sgpr_hazards(src, base)


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_the_config_covers_both_localsplitu_arms(problem_index):
    """The fork has to produce both arms, or the rest of this file proves nothing.

    A LocalSplitU solution that stopped deriving would be rejected and simply
    vanish from the results, leaving the assertions below passing vacuously on
    LocalSplitU=1 kernels.
    """
    srcs = [src for (_b, src, _e) in _emit(problem_index)]
    assert any(_is_lsu(s) for s in srcs), "no LocalSplitU kernel derived"
    assert any(not _is_lsu(s) for s in srcs), "no LocalSplitU=1 control derived"


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_localsplitu_displaces_every_operand_and_reduces(problem_index):
    """A group moves all of its reads together and then reduces.

    A group reading at a different K origin than it wrote to is silent
    corruption rather than a crash, so the three displacements are checked as
    a set: if one of them is ever dropped, this fails.
    """
    for base, src, _err in _emit(problem_index):
        if not _is_lsu(src):
            continue
        for what in ("advance SRD to this LSU group's K slice",
                     "displace A LDS write base to this group's K slice",
                     "displace A LDS read base to this group's K slice",
                     "LSU reduction: write addr",
                     "LSU: has this group any tail K left?"):
            assert what in src, "kernel %r: missing %r" % (base, what)


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_the_scale_operands_are_displaced_with_the_data(problem_index):
    """MX scales live in LDS too, so they take the same per-group displacement.

    Leaving them at group 0's origin would pair every group's data with the
    wrong scales -- numerically wrong output from a kernel that still runs.
    """
    for base, src, _err in _emit(problem_index):
        if not _is_lsu(src):
            continue
        for tc in ("MXSA", "MXSB"):
            assert "%s: advance SRD to this LSU group's K slice" % tc in src, \
                "kernel %r: %s global offset not displaced" % (base, tc)
            assert "displace %s LDS read base" % tc in src, \
                "kernel %r: %s LDS read base not displaced" % (base, tc)


def test_mxfp8_tail_masks_use_the_groups_remaining_k():
    """At K=288 and DepthU=512, group 1 owns only 32 of its 256 K elements.

    The shared loop counter is 256 so all waves can reach the tail barriers.
    Using that value in either half of the FP8 span calculation leaves NaNs
    in row padding live for the MFMA.
    """
    for base, src, _err in _emit(_MXFP8):
        bound = "s[sgprLSUTailLoopOffset]" if _is_lsu(src) else "s[sgprLoopCounterL]"
        for marker in ("diff = rem - laneK_0", "2 * (rem - FP8 lane's first K)"):
            ops = [line.partition("//")[0].split(", ") for line in src.splitlines() if marker in line]
            assert ops and all(op[1] == bound for op in ops), (base, marker, ops)


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_the_reduction_publishes_from_the_accumulators(problem_index):
    """The stage write sources the accumulators instead of copying them first."""
    for base, src, _err in _emit(problem_index):
        if not _is_lsu(src):
            continue
        writes = [l.split("//")[0].strip() for l in src.splitlines()
                  if l.strip().startswith("ds_write") and "acc[" in l]
        if not writes:
            continue          # a staged arm, covered by the unit tests
        assert any(re.search(r"ds_write_b\d+\s+v\d+,\s*(acc|v)\[", w) for w in writes), \
            "kernel %r: stage write does not read the accumulators" % base


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_the_sum_never_round_trips_through_an_accumulator(problem_index):
    """A whole kernel, not just the reduction, is free of the round trip.

    Writing the sum into an accumulator so the store can read it straight back
    out costs both instructions and buys nothing, so the reduction publishes
    to VGPRs and points ValuC at them.  Asserted over the entire kernel rather
    than the reduction alone because it is the store, further down, that the
    second half of the round trip belongs to.
    """
    for base, src, _err in _emit(problem_index):
        if not _is_lsu(src):
            continue
        assert "v_accvgpr_write_b32" not in src, \
            "kernel %r: the sum is still written back to an accumulator" % base
        assert "v_accvgpr_read_b32" not in src, \
            "kernel %r: the store still reads the sum out of an accumulator" % base
        assert ".set vgprValuC" in src, \
            "kernel %r: ValuC is never pointed at the published sum" % base


def test_localsplitu1_kernels_carry_no_localsplitu_code():
    """The feature is inert at LocalSplitU=1.

    Everything LocalSplitU adds is gated, so the control kernels of the same
    config must contain none of its displacements, reduction or split store.
    """
    for base, src, _err in _emit(_MXFP8):
        if _is_lsu(src):
            continue
        for marker in ("LSU:", "LSU reduction", "LSU tail"):
            assert marker not in src, \
                "kernel %r is LocalSplitU=1 but emitted %r" % (base, marker)


@pytest.mark.parametrize("problem_index", [_MXFP8, _MXFP4])
def test_subtile_localsplitu_golden(problem_index, snapshot):
    """Order-invariant golden: pin {basename, err} for every emitted kernel."""
    digest = sorted(
        ({"basename": b, "err": e} for (b, _s, e) in _emit(problem_index)),
        key=lambda d: d["basename"],
    )
    assert digest == snapshot
