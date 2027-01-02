# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tiled wgrad's 16-bit dW forms (``dw16``, ``pk16``): their gate and their
launch signature.

``pk16`` adds ``(c, c + 1)`` as one packed dword atomic, so every pair must
start on an even dW element: with ``cpg`` a multiple of 8 every filter row of
``K * KH * KW`` rows of ``cpg`` channels starts even. The validator's channel
gate is that bound; an odd or non-multiple-of-8 ``cpg`` is refused with it.

The launch signature's ``D`` must be the element type the kernel declares:
``emit_direct_params`` makes it 16-bit for ``dw16`` and for ``pk16``, and keeps
the fp32 dW (or the ``slab`` fold's fp32 scratch) otherwise.
"""

from __future__ import annotations

import pytest

from kernels.common.conv_abi import (
    conv_direct_args_signature,
    conv_direct_output_is_16bit,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_tiled import (
    DirectWgradTiledSpec,
    build_direct_wgrad_tiled,
    is_valid_wgrad_tiled_spec,
)


def _problem(**over) -> DirectConvProblem:
    kw = dict(
        N=2, H=16, W=32, groups=1, cpg=64, kpg=64, KH=3, KW=3, PAD=1, stride=1,
        dtype="fp16",
    )  # fmt: skip
    kw.update(over)
    return DirectConvProblem(**kw)


def _d_type(signature) -> str:
    (d,) = [a for a in signature if a["name"] == "D"]
    return d["type"]


def test_pk16_takes_a_cpg_multiple_of_8():
    ok, why = is_valid_wgrad_tiled_spec(
        DirectWgradTiledSpec(problem=_problem(), pk16=True)
    )
    assert ok, why


@pytest.mark.parametrize("cpg", [63, 12, 9, 7])
def test_pk16_refuses_a_cpg_that_starts_a_pair_odd(cpg):
    ok, why = is_valid_wgrad_tiled_spec(
        DirectWgradTiledSpec(problem=_problem(cpg=cpg), pk16=True)
    )
    assert not ok
    assert why == "cpg must be a multiple of 8 and kpg of 4"


@pytest.mark.parametrize(
    "knobs, d16",
    [
        ({}, False),
        ({"pk16": True}, True),
        ({"dw16": True, "one_split": True}, True),
        ({"slab": True}, False),
    ],
    ids=["fp32", "pk16", "dw16", "slab"],
)
def test_the_signature_d_is_the_kernels_d(knobs, d16):
    spec = DirectWgradTiledSpec(problem=_problem(), **knobs)
    ok, why = is_valid_wgrad_tiled_spec(spec)
    assert ok, why
    assert conv_direct_output_is_16bit(spec) is d16
    sig = conv_direct_args_signature("fp16", direction="wgrad", spec=spec)
    assert _d_type(sig) == ("ptr<f16, global>" if d16 else "ptr<f32, global>")
    # The kernel declares the same D: a 16-bit pointer exactly when d16.
    kernel = build_direct_wgrad_tiled(spec, arch="gfx950")
    (d_param,) = [p for p in kernel.params if p.name == "D"]
    assert ("f16" in str(d_param.type)) is d16, str(d_param.type)


def test_the_flag_alone_still_selects_the_16bit_d():
    sig = conv_direct_args_signature("bf16", direction="wgrad", dw16=True)
    assert _d_type(sig) == "ptr<bf16, global>"
    plain = DirectWgradTiledSpec(problem=_problem())
    sig = conv_direct_args_signature("fp16", direction="wgrad", spec=plain)
    assert _d_type(sig) == "ptr<f32, global>"
