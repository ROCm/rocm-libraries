# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every flag of a conv spec that shapes a kernel is refused unless it is a bool.

A flag read by truthiness would turn ``"false"`` (truthy) or ``1`` into a
different valid kernel -- e.g. ``prefetch_global_regs="false"`` named and built
the ``_pgr`` kernel. Every spec in ``_BUILDERS`` (the implicit-GEMM forward
and wgrad specs, the forward flex / rr / rr-wfmt / tap1d specs, the direct wgrad
tiled, gather, depthwise LDS and MFMA wgrad specs, the generic and windowed
depthwise dgrad direct specs, the dgrad filter transpose spec and the runtime
Winograd filter spec) refuses a non-bool in ``__post_init__``
(``require_annotated_bool_fields``); every field annotated ``bool`` is covered,
so a flag added later is covered with no edit here. The
C++ binding reads the flags of the specs it takes as a dict
(``ImplicitGemmConvSpec``, ``FwdFlexMfmaSpec``, ``DirectConvSpec``,
``WgradConvSpec``) with ``dict_spec_flag``, which refuses the same values.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from rocke.helpers.spec import annotated_bool_fields

from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_direct_dw_wgrad import DwWgradLdsSpec
from kernels.common.conv_direct_dw_wgrad_mfma import DwWgradMfmaSpec
from kernels.common.conv_direct_fwd_flex_mfma import FwdFlexMfmaSpec
from kernels.common.conv_direct_fwd_rr_mfma import FwdRrMfmaSpec, FwdRrWfmtSpec
from kernels.common.conv_direct_fwd_tap1d_mfma import FwdTap1dMfmaSpec
from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    DirectConvSpec,
    DirectDepthwiseDgradWindowedSpec,
    DirectTransposeWeightsDgradSpec,
)
from kernels.common.conv_direct_wgrad_gather import WgradGatherSpec
from kernels.common.conv_direct_wgrad_tiled import DirectWgradTiledSpec
from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec
from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec
from kernels.common.conv_winograd_fwd_rt import RtFilterSpec

_DIRECT = DirectConvProblem(
    N=2, H=20, W=24, groups=1, cpg=128, kpg=128, KH=3, KW=3, PAD=1, stride=1
)


def _igemm(**kw) -> ImplicitGemmConvSpec:
    return ImplicitGemmConvSpec(
        problem=ConvProblem(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        tile_m=32,
        tile_n=32,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=64,
        **kw,
    )


_BUILDERS = {
    ImplicitGemmConvSpec: _igemm,
    FwdFlexMfmaSpec: lambda **kw: FwdFlexMfmaSpec(problem=_DIRECT, **kw),
    FwdRrMfmaSpec: lambda **kw: FwdRrMfmaSpec(problem=_DIRECT, **kw),
    FwdTap1dMfmaSpec: lambda **kw: FwdTap1dMfmaSpec(problem=_DIRECT, **kw),
    FwdRrWfmtSpec: lambda **kw: FwdRrWfmtSpec(problem=_DIRECT, **kw),
    DirectWgradTiledSpec: lambda **kw: DirectWgradTiledSpec(problem=_DIRECT, **kw),
    DwWgradLdsSpec: lambda **kw: DwWgradLdsSpec(problem=_DIRECT, **kw),
    DwWgradMfmaSpec: lambda **kw: DwWgradMfmaSpec(problem=_DIRECT, **kw),
    WgradGatherSpec: lambda **kw: WgradGatherSpec(problem=_DIRECT, **kw),
    DirectConvSpec: lambda **kw: DirectConvSpec(problem=_DIRECT, **kw),
    DirectDepthwiseDgradWindowedSpec: lambda **kw: DirectDepthwiseDgradWindowedSpec(
        problem=_DIRECT, **kw
    ),
    DirectTransposeWeightsDgradSpec: lambda **kw: DirectTransposeWeightsDgradSpec(
        problem=_DIRECT, **kw
    ),
    WgradConvSpec: lambda **kw: WgradConvSpec(
        problem=ConvProblem(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1), **kw
    ),
    RtFilterSpec: lambda **kw: RtFilterSpec(**kw),
}

#: Fields annotated bool that also take other values: FwdFlexMfmaSpec.xcd is
#: 2 or 3 as well (ABI 28); fwd_flex_mfma_reason and engine_bridge._xcd_int
#: check it instead.
_NOT_BOOL_ONLY = {(FwdFlexMfmaSpec, "xcd")}

_CASES = [
    pytest.param(cls, flag, id=f"{cls.__name__}.{flag}")
    for cls in _BUILDERS
    for flag in annotated_bool_fields(cls)[0]
    if (cls, flag) not in _NOT_BOOL_ONLY
]


def test_the_new_flags_are_covered():
    flags = {cls: set(annotated_bool_fields(cls)[0]) for cls in _BUILDERS}
    assert {"prefetch_global_regs", "patch"} <= flags[ImplicitGemmConvSpec]
    assert {"xcd", "wt", "sw", "xt8"} <= flags[FwdFlexMfmaSpec]
    assert {"unfold", "xcd", "grp"} <= flags[FwdRrMfmaSpec]
    assert flags[FwdTap1dMfmaSpec] == {"one"}
    assert flags[FwdRrWfmtSpec] == {"dg", "t8"}
    assert {"one_split", "dw16", "pk16", "gpack", "slab", "l64"} <= flags[
        DirectWgradTiledSpec
    ]
    assert flags[DwWgradLdsSpec] == {"xcd_pair"}
    assert flags[DwWgradMfmaSpec] == {"xcd_pair", "swz", "adir"}
    assert flags[WgradGatherSpec] == {"grouped"}
    assert {"dense", "lds_swz", "xcd_tiles"} <= flags[DirectDepthwiseDgradWindowedSpec]
    assert "xcd_tiles" in flags[DirectConvSpec]
    assert "prefetch_global_regs" in flags[WgradConvSpec]
    assert flags[RtFilterSpec] == {"dgrad"}
    assert flags[DirectTransposeWeightsDgradSpec] == {"runtime_channels", "tiled"}


@pytest.mark.parametrize("cls, flag", _CASES)
@pytest.mark.parametrize(
    "value", ["false", 1, 0, np.bool_(True)], ids=["str", "one", "zero", "np_bool"]
)
def test_a_flag_that_is_not_a_bool_is_refused(cls, flag, value):
    with pytest.raises(ValueError, match=rf"{cls.__name__} failed - .*{flag}"):
        _BUILDERS[cls](**{flag: value})


@pytest.mark.parametrize("cls, flag", _CASES)
def test_a_bool_flag_constructs(cls, flag):
    spec = _BUILDERS[cls](**{flag: True})
    assert getattr(spec, flag) is True
    # dataclasses.replace re-runs __post_init__, so it is refused too.
    with pytest.raises(ValueError):
        dataclasses.replace(spec, **{flag: "true"})


try:
    import rocke_library_engine as _ENGINE
except ImportError:  # the C++ engine is not built here
    _ENGINE = None

# A dict-reading C++ binding of each owner, called with only the flag set: the
# spec reader (dict_spec_flag) refuses it before any kernel is built.
_CPP_READERS = {
    "ImplicitGemmConvSpec": lambda d: _ENGINE.conv_implicit_gemm_lower_llvm(
        d, arch="gfx942"
    ),
    "DirectConvSpec": lambda d: _ENGINE.conv_direct_grouped_lower_llvm(
        {"kind": "generic", **d}, arch="gfx942"
    ),
    "WgradConvSpec": lambda d: _ENGINE.conv_wgrad_workspace_bytes(d),
}
_CPP_CASES = [
    pytest.param(owner, flag, id=f"{owner}.{flag}")
    for owner, cls in (
        ("ImplicitGemmConvSpec", ImplicitGemmConvSpec),
        ("DirectConvSpec", DirectConvSpec),
        ("WgradConvSpec", WgradConvSpec),
    )
    for flag in (
        "chiplet_swizzle",
        "xcd_tiles",
        "prefetch_global_regs",
        "two_stage",
        "uniform_k_decode",
        "lds_swizzle",
        "group_fast_raster",
    )
    if flag in annotated_bool_fields(cls)[0]
]


@pytest.mark.skipif(_ENGINE is None, reason="rocke_library_engine is not built")
@pytest.mark.parametrize("owner, flag", _CPP_CASES)
@pytest.mark.parametrize("value", ["false", 1], ids=["str", "one"])
def test_the_cpp_binding_refuses_a_flag_that_is_not_a_bool(owner, flag, value):
    with pytest.raises(ValueError, match=rf"{owner} failed - {flag}=.*expected a bool"):
        _CPP_READERS[owner]({flag: value})


@pytest.mark.skipif(_ENGINE is None, reason="rocke_library_engine is not built")
@pytest.mark.parametrize("value", [True, False, 1.0, "1"], ids=str)
def test_the_cpp_binding_refuses_a_regt_prefetch_that_is_not_an_int(value):
    """regt_prefetch is read like out_nchw: exactly an int (True would build
    an rtp1 kernel Python refuses)."""
    with pytest.raises(TypeError, match=r"regt_prefetch must be an int"):
        _CPP_READERS["ImplicitGemmConvSpec"]({"regt_prefetch": value})


def test_the_flex_xcd_takes_its_int_forms():
    """xcd is the one flex knob annotated bool that is not bool-only: 2 and 3
    construct, and the validator refuses any other value."""
    from kernels.common.conv_direct_fwd_flex_mfma import fwd_flex_mfma_reason

    for value in (2, 3):
        assert _BUILDERS[FwdFlexMfmaSpec](xcd=value).xcd == value
    why = fwd_flex_mfma_reason(_BUILDERS[FwdFlexMfmaSpec](xcd="false"))
    assert why == "xcd: off, on, 2 (contiguous XCD runs) or 3 (no rotation)"
