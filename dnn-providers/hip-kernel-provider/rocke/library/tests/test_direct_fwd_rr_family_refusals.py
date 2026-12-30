# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the rr, rowstream and tap1d forward direct kernels refuse.

The three gfx950 LDS-DMA MFMA forwards decide whether an arch can run them
through ``direct_lds_dma_mfma_caps_reason`` (covered with stand-in targets in
``test_direct_lds_dma_mfma_caps.py``); here each builder refuses a real arch
without the capability, a wave32 spec, the gfx950-only XCD walk elsewhere,
and every i32 buffer-range bound of its validator, as
``test_direct_fwd_flex_mfma.py`` does for flex. A refused spec makes
``build_*`` raise ``ValueError``.

CPU only.
"""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import pytest

from kernels.common.conv_direct_fwd_rowstream_mfma import (
    FwdRowstreamMfmaSpec,
    build_fwd_rowstream_mfma,
    fwd_rowstream_mfma_reason,
)
from kernels.common.conv_direct_fwd_rr_mfma import (
    FwdRrMfmaSpec,
    build_fwd_rr_mfma,
    fwd_rr_mfma_reason,
)
from kernels.common.conv_direct_fwd_tap1d_mfma import (
    FwdTap1dMfmaSpec,
    build_fwd_tap1d_mfma,
    fwd_tap1d_mfma_reason,
)
from kernels.common.conv_direct_grouped import I32_MAX, DirectConvProblem
from rocke.core.arch import ArchTarget


def _p(**kw) -> DirectConvProblem:
    base = dict(
        N=2, H=20, W=24, groups=1, cpg=128, kpg=128, KH=3, KW=3, PAD=1, stride=1
    )
    base.update(kw)
    return DirectConvProblem(dtype="bf16", **base)


def _rr(unfold=False, **kw):
    return FwdRrMfmaSpec(problem=_p(**kw), unfold=unfold)


def _rowstream(**kw):
    p = _p(**{"cpg": 64, "kpg": 64, "W": 64, **kw})
    return FwdRowstreamMfmaSpec(problem=p, c=p.cpg, k=p.kpg)


def _tap1d(**kw):
    p = _p(**{"H": 4, "W": 200, "KH": 1, "KW": 7, "PAD": 0, "pad_w": 3, **kw})
    return FwdTap1dMfmaSpec(problem=p, one=p.cpg == 64)


_FAMILIES = {
    "rr": (_rr, fwd_rr_mfma_reason, build_fwd_rr_mfma),
    "rowstream": (_rowstream, fwd_rowstream_mfma_reason, build_fwd_rowstream_mfma),
    "tap1d": (_tap1d, fwd_tap1d_mfma_reason, build_fwd_tap1d_mfma),
}


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_the_base_spec_is_valid_on_gfx950(family):
    make, reason, _ = _FAMILIES[family]
    assert reason(make(), "gfx950") is None


@pytest.mark.parametrize(
    "arch, want",
    [
        ("gfx942", "fwd_{f}_mfma needs the 16-byte LDS DMA (absent on gfx942)"),
        ("gfx90a", "fwd_{f}_mfma needs the 16-byte LDS DMA (absent on gfx90a)"),
        ("gfx1100", "fwd_{f}_mfma is a wave64 MFMA kernel"),
    ],
)
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_an_arch_without_the_capabilities_is_refused(family, arch, want):
    make, reason, build = _FAMILIES[family]
    spec = make()
    assert reason(spec, arch) == want.format(f=family)
    with pytest.raises(ValueError, match="16-byte LDS DMA|wave64"):
        build(spec, arch=arch)


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_a_wave32_spec_is_refused(family):
    make, reason, build = _FAMILIES[family]
    spec = replace(make(), wave_size=32)
    assert reason(spec, "gfx950") == f"fwd_{family}_mfma is a wave64 MFMA kernel"
    with pytest.raises(ValueError, match="wave64"):
        build(spec, arch="gfx950")


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_a_non_mfma_dtype_is_refused(family):
    make, reason, _ = _FAMILIES[family]
    spec = make()
    spec = replace(spec, problem=replace(spec.problem, dtype="fp32"))
    assert reason(spec, "gfx950") == "fp16/bf16 only"


def test_rr_xcd_walk_is_gfx950_only():
    spec = replace(_rr(), xcd=True)
    assert fwd_rr_mfma_reason(spec, "gfx950") is None
    # Another arch with every capability gfx950 has: only the XCD walk refuses.
    gfx950 = ArchTarget.from_gfx("gfx950")
    with mock.patch.object(ArchTarget, "from_gfx", return_value=gfx950):
        why = fwd_rr_mfma_reason(spec, "gfx942")
        assert why is not None and why.startswith("xcd:"), why
        with pytest.raises(ValueError, match="xcd"):
            build_fwd_rr_mfma(spec, arch="gfx942")


_I32_CASES = [
    # rr: one image of the input, of the output, and the formatted weights
    ("rr", dict(H=1024, W=1024, cpg=1024, kpg=128), "input image exceeds"),
    ("rr", dict(H=1024, W=1024, cpg=128, kpg=1024), "output image exceeds"),
    ("rr", dict(H=8, W=8, cpg=16384, kpg=16384), "weights exceeds"),
    # rr unfold: the input and the output ranges of a tile cover 32 images
    (
        "rr_unfold",
        dict(N=64, H=65536, W=1, KW=1, pad_w=0, cpg=1024, kpg=128),
        "unfold: 32 input images exceed",
    ),
    (
        "rr_unfold",
        dict(N=64, H=65536, W=1, KW=1, pad_w=0, cpg=128, kpg=1024),
        "unfold: 32 output images exceed",
    ),
    # rowstream: the whole input and output tensors
    ("rowstream", dict(N=4096, H=64, W=64, cpg=64, kpg=64), "input exceeds"),
    ("rowstream", dict(N=6000, H=64, W=64, cpg=32, kpg=64), "output exceeds"),
    # tap1d: the whole input, output and weights
    ("tap1d", dict(N=4096, H=16, W=256, cpg=128, kpg=128), "input exceeds"),
    ("tap1d", dict(N=1024, H=16, W=256, cpg=64, kpg=512), "output exceeds"),
    ("tap1d", dict(N=1, H=1, W=16, cpg=16384, kpg=16384), "weights exceeds"),
]


@pytest.mark.parametrize(
    "family, dims, want", _I32_CASES, ids=[f"{c[0]}-{c[2]}" for c in _I32_CASES]
)
def test_each_i32_buffer_range_is_bounded(family, dims, want):
    if family == "rr_unfold":
        make, reason, build = _rr, fwd_rr_mfma_reason, build_fwd_rr_mfma
        spec = make(unfold=True, **dims)
    else:
        make, reason, build = _FAMILIES[family]
        spec = make(**dims)
    why = reason(spec, "gfx950")
    assert why is not None and why.startswith(want), why
    assert str(I32_MAX) in why or "i32" in why
    with pytest.raises(ValueError, match="i32"):
        build(spec, arch="gfx950")
