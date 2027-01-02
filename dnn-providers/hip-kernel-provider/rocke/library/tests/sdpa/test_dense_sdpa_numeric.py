# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dense SDPA binding on GPU, against the case-table oracle.

Every ``cases.py`` case the dense binding admits on the live arch, all tiers,
is bound with ``sdpa_dense_bind``, launched twice (the second launch reuses
the bound buffers) and compared with ``sdpa_reference``, fully masked rows
included (O = 0, LSE = -inf). The arrays are rocKE ``DeviceArray`` s, so no
torch is needed; a few cases also run with torch tensors, the production
callers' kind, where torch is installed.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from rocke.tests.gpu import probe_device_arch
from rocke.tests.lanes import TICKET, arch_skip_reason, import_or_skip_until

from dispatch.sdpa.bind_dense import sdpa_dense_admits, sdpa_dense_bind
from tests.sdpa import cases as C
from tests.sdpa.binding_harness import (
    bind_and_check,
    bind_and_check_request,
    torch_caller_cases,
)
from tests.sdpa.request_bridge import request_from_case
from tests.sdpa.request_cases import (
    MASK_BH_FORMS,
    explicit_dropout,
    make_request,
    packed,
    seeded_dropout,
)

_ARCHES = ("gfx942", "gfx950")
_FOUND, _ABSENCE = probe_device_arch()
ARCH = _FOUND if _FOUND in _ARCHES else None

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        ARCH is None,
        reason=arch_skip_reason(
            _ARCHES,
            f"the dense SDPA binding numerics need one of {list(_ARCHES)}; "
            f"found {_FOUND or _ABSENCE}",
        ),
    ),
]

_CASES = (
    []
    if ARCH is None
    else [
        c
        for c in C.all_cases()
        if ARCH in c.archs and sdpa_dense_admits(request_from_case(c, ARCH))[0]
    ]
)


@pytest.mark.parametrize("case", _CASES, ids=[c.id for c in _CASES])
def test_admitted_case_matches_sdpa_reference(case):
    req = request_from_case(case, ARCH)
    assert bind_and_check(sdpa_dense_bind, case, req) == []


@pytest.mark.parametrize("by_value", [False, True], ids=["device", "by_value"])
def test_seeded_dropout_matches_the_request_reference(by_value):
    """Dispatch, bind and launch a seeded causal dropout request with LSE; O
    against the SEM-015 mask, LSE pre-dropout."""
    req = make_request(
        arch=ARCH,
        s_q=256,
        s_kv=256,
        d=128,
        right_bound=0,
        stats=packed((2, 4, 256, 1)),
        dropout=seeded_dropout(0.2, by_value=by_value),
    )
    assert sdpa_dense_admits(req) == (True, "ok")
    bind_and_check_request(sdpa_dense_bind, req, seed=7)


def test_rng_dump_is_the_mask_the_kernel_drew():
    """The causal dump covers the keys the kernel skips too, and O matches the
    reference drawn with it, as hipDNN's harness relies on."""
    req = make_request(
        arch=ARCH,
        s_q=256,
        s_kv=256,
        d=128,
        right_bound=0,
        dropout=replace(seeded_dropout(0.2), rng_dump=packed((2, 4, 256, 256))),
    )
    assert sdpa_dense_admits(req) == (True, "ok")
    bind_and_check_request(sdpa_dense_bind, req, seed=7)


def _dropout_mask_request(mask_bh, *, by_value, right_bound=0):
    s = 256
    return make_request(
        arch=ARCH,
        s_q=s,
        s_kv=s,
        d=128,
        right_bound=right_bound,
        stats=packed((2, 4, s, 1)),
        dropout=explicit_dropout((*mask_bh, s, s), by_value=by_value),
    )


@pytest.mark.parametrize(
    "mask_bh,by_value", list(MASK_BH_FORMS.values()), ids=list(MASK_BH_FORMS)
)
def test_dropout_mask_matches_the_request_reference(mask_bh, by_value):
    """Dispatch, bind and launch a causal explicit-mask request with LSE: the
    mask's non-binary weights and the scale multiply P, LSE stays
    pre-dropout."""
    req = _dropout_mask_request(mask_bh, by_value=by_value)
    assert sdpa_dense_admits(req) == (True, "ok")
    bind_and_check_request(sdpa_dense_bind, req, seed=7)


def test_dropout_mask_without_causal_matches_the_request_reference():
    """Every key tile is visited, so every mask element is read."""
    req = _dropout_mask_request(
        MASK_BH_FORMS["full-device"][0], by_value=False, right_bound=-1
    )
    assert sdpa_dense_admits(req) == (True, "ok")
    bind_and_check_request(sdpa_dense_bind, req, seed=7)


_TORCH_CASES = torch_caller_cases(_CASES)


@pytest.mark.parametrize("case", _TORCH_CASES, ids=[c.id for c in _TORCH_CASES])
def test_torch_callers_match_sdpa_reference(case):
    """The production callers pass torch tensors: a few cases with them,
    against the same numpy oracle."""
    import_or_skip_until("torch", TICKET)
    req = request_from_case(case, ARCH)
    assert bind_and_check(sdpa_dense_bind, case, req, torch_tensors=True) == []
