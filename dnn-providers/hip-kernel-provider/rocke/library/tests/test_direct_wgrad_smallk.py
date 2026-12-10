# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Gates, fold contract and AOT grid of the small-K VALU wgrad (CPU only).

The C++ twin (``conv_direct_wgrad_smallk.cpp``) is held to the same IR and
the same refusals by the ``conv_direct_wgrad_smallk`` parity pair
(``tests/parity/conv_direct_wgrad_smallk_emit``).
"""

import pytest

from kernels.common.conv_direct_dw_wgrad import DwWgradFoldSpec
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_smallk import (
    WGRAD_SMALLK_FAMILIES,
    WgradSmallKSpec,
    build_wgrad_smallk,
    is_valid_wgrad_smallk_spec,
)


def _problem(**kw):
    base = dict(
        N=2, H=16, W=16, groups=1, cpg=320, kpg=4, KH=3, KW=3, PAD=1, dtype="bf16"
    )
    base.update(kw)
    return DirectConvProblem(**base)


_RDNA4 = ("gfx1200", "gfx1201", "gfx12-generic")
_RDNA3 = ("gfx1100", "gfx1151", "gfx11-generic")


def test_families():
    assert WGRAD_SMALLK_FAMILIES == ("gfx12_rdna", "gfx11_rdna")


@pytest.mark.parametrize("arch", _RDNA4 + _RDNA3)
def test_rdna_wave32_accepts_and_builds(arch):
    spec = WgradSmallKSpec(problem=_problem())
    assert is_valid_wgrad_smallk_spec(spec, arch) == (True, "ok")
    assert build_wgrad_smallk(spec, arch).name == spec.kernel_name()


@pytest.mark.parametrize("arch", ["gfx950", "gfx942", "gfx1250"])
def test_other_arches_are_refused(arch):
    ok, why = is_valid_wgrad_smallk_spec(WgradSmallKSpec(problem=_problem()), arch)
    assert (ok, why) == (False, "wave32 RDNA only (gfx12_rdna, gfx11_rdna)")


@pytest.mark.parametrize(
    "kw, knobs, reason",
    [
        (dict(groups=2, cpg=160, kpg=2), {}, "dense"),
        (dict(stride=2), {}, "stride 1"),
        (dict(kpg=16), {}, "small K"),
        (dict(cpg=322), dict(cpl=4), "multiple of cpl"),
        (dict(kpg=8), dict(cpl=4), "accumulators"),
        (dict(kpg=8, dtype="fp16"), {}, "accumulators"),
        (dict(dil_h=2, dil_w=2), {}, "dilat"),
        (dict(), dict(cpl=4, waves=4), "LDS"),
    ],
)
def test_gates(kw, knobs, reason):
    ok, why = is_valid_wgrad_smallk_spec(
        WgradSmallKSpec(problem=_problem(**kw), **knobs), "gfx1201"
    )
    assert not ok and reason in why


def test_partitions_and_workspace_follow_the_fold_contract():
    spec = WgradSmallKSpec(problem=_problem(N=8, H=96, W=96), target_blocks=512)
    # 5 channel blocks of 64; min(ceil(768 / 4), ceil(512 / 5)) partitions.
    assert spec.launch_geometry() == ((5, 103, 1), (128, 1, 1))
    assert spec.fold_taps() == 1
    assert spec.fold_channels() == 4 * 9 * 320
    assert spec.workspace_bytes() == 103 * 4 * 9 * 320 * 4


def test_fold_is_a_plain_partition_sum():
    from kernels.conv.direct_variants import direct_wgrad_fold_knobs

    assert direct_wgrad_fold_knobs("direct_wgrad_smallk", 3, 3, 0) == {"taps": 1}
    assert DwWgradFoldSpec(taps=1).kernel_name().endswith("t1")


@pytest.mark.parametrize("arch", _RDNA4 + _RDNA3)
def test_aot_grid_on_rdna(arch):
    from kernels.conv import direct_aot_jobs as D

    direction, caps_list = D.DIRECT_CAPABILITIES["direct_wgrad_smallk"]
    assert direction == "wgrad"
    assert [(c.KH, c.PAD, c.kpg) for c in caps_list] == [(3, 1, 3), (3, 1, 4)]
    table = D.WGRAD_SMALLK_RDNA3_KNOBS if arch in _RDNA3 else D.WGRAD_SMALLK_RDNA_KNOBS
    for caps in caps_list:
        rows = table[caps.kpg]
        knobs = list(D._knob_grid("direct_wgrad_smallk", arch, "bf16", caps))
        assert len(knobs) == len(rows) * len(D.WGRAD_SMALLK_BLOCKS)
        probe = D.probe_problem(caps, "fp16", "direct_wgrad_smallk")
        for k in knobs:
            # Every row is valid for both dtypes (fp16 has the tighter budget).
            spec = WgradSmallKSpec(problem=probe, **k)
            assert is_valid_wgrad_smallk_spec(spec, arch) == (True, "ok"), k


@pytest.mark.parametrize("arch", ["gfx950", "gfx942", "gfx1250"])
def test_aot_grid_empty_elsewhere(arch):
    from kernels.conv import direct_aot_jobs as D

    _, caps_list = D.DIRECT_CAPABILITIES["direct_wgrad_smallk"]
    assert not list(D._knob_grid("direct_wgrad_smallk", arch, "bf16", caps_list[0]))
