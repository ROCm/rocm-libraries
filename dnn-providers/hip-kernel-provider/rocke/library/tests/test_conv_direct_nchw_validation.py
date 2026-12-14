# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only checks of the native-NCHW direct conv validators.

Each family's validator must refuse what its kernel cannot compute -- with a
reason, never an exception: a problem outside the family (groups, dtype,
dilation, stride, an unaligned width), a knob below 1 (every tile, wave and
chunk knob divides somewhere in the derived geometry) and an operand that
reaches the masked-access offset. The C++ twins refuse
the same configs; ``tests/parity/conv_direct_nchw_*_emit.{c,py}`` pin that
both engines agree (a SIGFPE there reads as a CRASH, not a refusal).

No GPU, no torch.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_common import check_positive
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    is_valid_direct_nchw_dgrad_spec,
)
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    is_valid_direct_nchw_fwd_spec,
)
from kernels.common.conv_direct_nchw_wgrad import (
    DirectNchwWgradSpec,
    is_valid_direct_nchw_wgrad_spec,
)
from kernels.conv.direct_variants import (
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_WGRAD,
    validate_direct_spec,
)

_ARCH = "gfx950"
_FAMILIES = {
    "fwd": (DirectNchwFwdSpec, is_valid_direct_nchw_fwd_spec, DIRECT_NCHW_FWD),
    "dgrad": (DirectNchwDgradSpec, is_valid_direct_nchw_dgrad_spec, DIRECT_NCHW_DGRAD),
    "wgrad": (DirectNchwWgradSpec, is_valid_direct_nchw_wgrad_spec, DIRECT_NCHW_WGRAD),
}
# Knobs that divide somewhere in each family's derived geometry.
_DIVISOR_KNOBS = {
    "fwd": ("tile_i", "tile_j", "tile_k", "ck", "waves_m", "waves_n", "wave_size"),
    "dgrad": ("tile_i", "tile_j", "tile_c", "ck", "waves_m", "waves_n", "wave_size"),
    "wgrad": (
        "tile_m",
        "tile_c",
        "tile_h",
        "tile_w",
        "waves_m",
        "waves_c",
        "waves_t",
        "y_groups",
    ),
}


def _problem(**kw):
    base = dict(
        N=2,
        H=32,
        W=32,
        groups=1,
        cpg=64,
        kpg=64,
        KH=3,
        KW=3,
        PAD=1,
        stride=1,
        dtype="fp16",
    )
    base.update(kw)
    return DirectConvProblem(**base)


def _spec(family, problem=None, **knobs):
    cls, _, _ = _FAMILIES[family]
    return cls(problem=problem or _problem(), **knobs)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_the_default_spec_is_valid(family):
    _, is_valid, _ = _FAMILIES[family]
    assert is_valid(_spec(family), _ARCH) == (True, "ok")


@pytest.mark.parametrize("family", sorted(_FAMILIES))
@pytest.mark.parametrize(
    "change, needle",
    [
        (dict(groups=2), "groups"),
        (dict(dtype="fp32"), "dtype"),
        (dict(dil_h=2, dil_w=2), "dilation"),
        (dict(stride=3), "stride"),
        (dict(W=12), "W"),
    ],
    ids=["groups2", "fp32", "dilation2", "stride3", "W12"],
)
def test_a_problem_outside_the_family_is_refused(family, change, needle):
    _, is_valid, variant = _FAMILIES[family]
    spec = _spec(family, _problem(**change))
    ok, why = is_valid(spec, _ARCH)
    assert not ok and needle in why, why
    # ... and the AOT sweep's entry point says the same, not an exception.
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)


@pytest.mark.parametrize(
    "family, knob",
    [(f, k) for f in sorted(_DIVISOR_KNOBS) for k in _DIVISOR_KNOBS[f]],
)
@pytest.mark.parametrize("value", [0, -1])
def test_a_knob_below_one_is_refused_with_a_reason(family, knob, value):
    _, is_valid, variant = _FAMILIES[family]
    spec = replace(_spec(family), **{knob: value})
    ok, why = is_valid(spec, _ARCH)
    assert not ok
    assert why == f"{knob} must be a positive integer (got {value})"
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)


@pytest.mark.parametrize("bad", [0, -3, 1.5, True, "8", None])
def test_check_positive_refuses_anything_but_a_positive_int(bad):
    with pytest.raises(ValueError, match="must be a positive integer"):
        check_positive(tile=bad)
    check_positive(tile=1, ck=32)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_an_operand_past_the_masked_access_offset_is_refused(family):
    # Masked accesses are redirected to a fixed byte offset past every
    # operand, so an operand reaching it would read or write real data:
    # N 16384 makes X 2 GiB. Half that fits, so the size is the reason.
    _, is_valid, variant = _FAMILIES[family]
    spec = _spec(family, _problem(N=16384))
    ok, why = is_valid(spec, _ARCH)
    assert not ok and "must fit below the masked" in why, why
    assert validate_direct_spec(variant, spec, _ARCH) == (False, why)
    assert is_valid(_spec(family, _problem(N=8192)), _ARCH) == (True, "ok")
