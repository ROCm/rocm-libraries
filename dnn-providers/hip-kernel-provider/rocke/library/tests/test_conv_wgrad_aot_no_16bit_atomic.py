# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``allow_16bit_atomic_split_k=False`` (the default) refuses only the single-stage
split-K instances (packed 16-bit atomic into dW), as the provider does by default
(``ROCKE_WGRAD_NO_16BIT_ATOMIC_SPLIT_K=0`` allows them); two-stage and unsplit ones
go on to rocKE's own offer."""

from types import SimpleNamespace

import pytest

from builders.common.convolution_backward_filter import _implicit_plan


class _ReachedOffer(Exception):
    pass


def _spec(split_k, two_stage):
    def to_identity():
        raise _ReachedOffer

    return SimpleNamespace(
        split_k=split_k, two_stage=two_stage, to_identity=to_identity
    )


def test_single_stage_split_k_is_refused():
    plan, why = _implicit_plan(_spec(2, 0), None, allow_16bit_atomic_split_k=False)
    assert plan is None
    assert "16-bit atomic split-K disabled" in why


def test_single_stage_split_k_is_refused_by_default():
    plan, why = _implicit_plan(_spec(2, 0), None)
    assert plan is None
    assert "16-bit atomic split-K disabled" in why


@pytest.mark.parametrize(
    ("split_k", "two_stage", "allow"),
    [(2, 1, False), (1, 0, False), (2, 0, True)],
)
def test_other_instances_reach_the_offer(split_k, two_stage, allow):
    with pytest.raises(_ReachedOffer):
        _implicit_plan(
            _spec(split_k, two_stage), None, allow_16bit_atomic_split_k=allow
        )
