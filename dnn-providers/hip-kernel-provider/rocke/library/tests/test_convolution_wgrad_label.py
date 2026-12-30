# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Label-carried gfx950 wgrad instances: the packaging predicate validates the
full label spec (carried knobs included), and the base identity is the label
minus its carried knobs, whatever order the label spells them in."""

import pytest

from builders.common import convolution_wgrad_label as lbl

_HEAD = "wgrad-direct_wgrad_tiled-fp16-2d-f1x3-p0x1-s1x1-d1x1-c0k0"
_BASE_KNOBS = [
    "prefetch=3",
    "row_unroll=4",
    "rows_per_seg=0",
    "target_blocks=512",
    "unfold_n=1",
    "wave_c16=2",
    "wave_k16=2",
    "waves_c=2",
    "waves_k=2",
]
_TAIL = "wave64-gfx950-llvm24"


def _label(*carried):
    return "-".join([_HEAD, *_BASE_KNOBS, *carried, _TAIL])


def _supports(label):
    return lbl.supports_gfx950_conv_wgrad_aot_c2b(lbl.label_spec(label, 1))


def test_the_base_label_and_a_valid_carried_label_are_packageable():
    assert _supports(_label()) == (True, "ok")
    assert _supports(_label("slab=true")) == (True, "ok")
    assert _supports(_label("cw=true", "slab=true")) == (True, "ok")


@pytest.mark.parametrize(
    "carried,reason",
    [
        (["cw=true"], "needs slab"),
        (["sflush=true"], "sflush"),
        (["sf_rot=1"], "sf_rot"),
    ],
)
def test_a_label_with_invalid_carried_knobs_is_refused(carried, reason):
    ok, why = _supports(_label(*carried))
    assert not ok
    assert why.startswith("label: ")
    assert reason in why


def test_the_base_identity_drops_the_carried_knobs_in_any_spelling():
    base = lbl.label_identities(_label())[1]
    for carried in (["slab=true"], ["cw=true", "slab=true"]):
        full, got = lbl.label_identities(_label(*carried))
        assert got == base
        assert set(lbl.carried(_label(*carried))) == {k.split("=")[0] for k in carried}
        assert full != base
    # Carried tokens placed ahead of the base knobs.
    shuffled = "-".join([_HEAD, "slab=true", *_BASE_KNOBS, _TAIL])
    assert lbl.label_identities(shuffled)[1] == base
