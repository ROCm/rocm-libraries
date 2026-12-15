# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``allow_16bit_atomic_split_k=False`` refuses only the single-stage split-K
instances (packed 16-bit atomic into dW), as the provider does under
``ROCKE_WGRAD_NO_16BIT_ATOMIC_SPLIT_K=1``; two-stage and unsplit ones go on to
rocKE's own offer."""

from types import SimpleNamespace

import pytest

from builders.common.convolution_backward_filter import _implicit_plan


class _ReachedOffer(Exception):
    pass


def _reached_offer():
    raise _ReachedOffer


# The opt-out is decided from the identity alone; anything that passes it goes
# on to the problem (rocKE's offer), which the stub makes observable.
_PROBLEM = SimpleNamespace(to_problem=_reached_offer)


def _spec(split_k, two_stage):
    identity = SimpleNamespace(split_k=split_k, two_stage=two_stage, dtype_d="fp16")
    return SimpleNamespace(
        split_k=split_k, two_stage=two_stage, to_identity=lambda: identity
    )


def test_single_stage_split_k_is_refused():
    plan, why = _implicit_plan(_spec(2, 0), _PROBLEM, allow_16bit_atomic_split_k=False)
    assert plan is None
    assert "16-bit atomic split-K disabled" in why


@pytest.mark.parametrize(
    ("split_k", "two_stage", "allow"),
    [(2, 1, False), (1, 0, False), (2, 0, True)],
)
def test_other_instances_reach_the_offer(split_k, two_stage, allow):
    with pytest.raises(_ReachedOffer):
        _implicit_plan(
            _spec(split_k, two_stage), _PROBLEM, allow_16bit_atomic_split_k=allow
        )
