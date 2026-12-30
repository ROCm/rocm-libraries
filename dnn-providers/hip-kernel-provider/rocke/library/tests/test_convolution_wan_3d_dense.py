# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The NDHWC 3x3x3 instances for many channels (builders/common/convolution_wan_3d_dense.py)."""

import dataclasses

import pytest

from builders.common import convolution_wan_3d as wan
from builders.common import convolution_wan_3d_dense as dense
from kernels.conv3d_wan import conv_implicit_gemm_dgrad as dgrad
from kernels.conv3d_wan.loads import CoalescedTileLoader
from rocke.core.ir import BF16

_LABELS = [label for labels in dense.LABELS.values() for label in labels]
_BUILDER = "gfx942_conv3d_wan_dense_aot"


def test_labels_are_new_and_unique():
    old = {label for labels in wan.LABELS.values() for label in labels}
    assert len(set(_LABELS)) == len(_LABELS)
    assert not old & set(_LABELS)


@pytest.mark.parametrize("label", _LABELS)
def test_instance_builds_with_its_folds(label):
    spec = dense.Gfx942Conv3dWanDenseAotSpec(label)
    names = set()
    for fold in ("", *(f"_fold{n or ''}" for n in spec.fold_slabs)):
        ok, why = getattr(dense, f"supports_{_BUILDER}{fold}")(spec)
        assert ok, why
        names.add(getattr(dense, f"build_{_BUILDER}{fold}")(spec).name)
    assert len(names) == 1 + len(spec.fold_slabs)


def test_a_fold_the_instance_does_not_have_is_refused():
    label = next(x for x in _LABELS if "-pbd1-" in x)
    spec = dense.Gfx942Conv3dWanDenseAotSpec(label)
    assert not dense.supports_gfx942_conv3d_wan_dense_aot_fold2(spec)[0]
    with pytest.raises(ValueError):
        dense.build_gfx942_conv3d_wan_dense_aot_fold2(spec)
    other = dataclasses.replace(spec, wave_size=32)
    assert not dense.supports_gfx942_conv3d_wan_dense_aot(other)[0]


def test_padded_loader_rounds_the_units_up():
    kw = dict(
        tile_rows=192,
        tile_cols=32,
        block_size=512,
        load_vec=8,
        elem_dtype=BF16,
        vector_axis="row",
    )
    padded = CoalescedTileLoader(**kw, row_kpack=2, kp_pad=True)
    assert padded.vecs_per_thread == 2
    with pytest.raises(ValueError):
        CoalescedTileLoader(**kw, row_kpack=2)


def test_padded_b_tile_needs_an_uneven_tile_and_the_plain_epilogue():
    label = next(x for x in dense.LABELS["dgrad"] if "-t256x96x32-" in x)
    spec = dense.Gfx942Conv3dWanDenseAotSpec(label).kernel_spec()
    for change in (dict(b_kp_pad=0), dict(tapk_pp_epi=2), dict(tile_n=128)):
        with pytest.raises(ValueError):
            dgrad.build_implicit_gemm_conv_dgrad(
                dataclasses.replace(spec, **change), arch="gfx942"
            )
